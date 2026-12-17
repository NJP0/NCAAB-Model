"""The daily run: add recent games from ESPN, fill in results and closing lines, re-fit the
ratings, predict today's games against DraftKings' lines and write the JSON the web page reads.

    python -m ncaab.pipeline              # today (US Eastern date)
    python -m ncaab.pipeline 2026-12-15   # a specific date
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import espn
from . import model as M
from . import ratings as R
from . import store
from .engine import Engine

ET = ZoneInfo('America/New_York')
LOG_FILE = os.path.join(store.ROOT, 'prediction_log.csv')
SITE_DATA = os.path.join(store.ROOT, 'docs', 'data')
MODEL_VERSION = 'v1-eff'
# 'live' = the daily run, before tip-off; 'backfill' = ncaab/backfill.py, after the fact but only
# from data available before the game, priced at the closing line
SOURCE = 'live'

LOG_COLS = [
    'date', 'game_id', 'start', 'home', 'away', 'home_id', 'away_id', 'neutral',
    # AP Top 25 rank at tip-off (blank = unranked)
    'home_ap', 'away_ap',
    # Projection
    'home_pts', 'away_pts', 'margin', 'total_proj', 'margin_sd', 'total_sd',
    # spreads of the curves used against the book's spread and total (wider: the line knows a lot)
    'cover_sd', 'over_sd',
    'home_win_prob', 'away_win_prob',
    # The line we priced (DraftKings via ESPN, last one before tip-off) and the model's chances on it
    'home_ml', 'away_ml', 'home_spread', 'home_spread_odds', 'away_spread_odds',
    'home_cover_prob', 'away_cover_prob', 'spread_push_prob',
    'total_line', 'over_odds', 'under_odds', 'over_prob', 'under_prob', 'total_push_prob',
    'model_version', 'source',
    # Result and closing line, filled in after the game
    'home_score', 'away_score', 'periods', 'home_won',
    'close_home_ml', 'close_away_ml', 'close_home_spread', 'close_home_spread_odds', 'close_away_spread_odds',
    'close_total', 'close_over_odds', 'close_under_odds',
]
INT_COLS = ['neutral', 'home_ml', 'away_ml', 'home_spread_odds', 'away_spread_odds', 'over_odds', 'under_odds',
            'home_score', 'away_score', 'periods', 'home_won', 'close_home_ml', 'close_away_ml',
            'close_home_spread_odds', 'close_away_spread_odds', 'close_over_odds', 'close_under_odds']
CLOSE_MAP = {'close_home_ml': 'line_home_ml', 'close_away_ml': 'line_away_ml',
             'close_home_spread': 'line_home_spread', 'close_home_spread_odds': 'line_home_spread_odds',
             'close_away_spread_odds': 'line_away_spread_odds', 'close_total': 'line_total',
             'close_over_odds': 'line_over_odds', 'close_under_odds': 'line_under_odds'}


def et_today():
    return datetime.now(ET).date().isoformat()


def shift(day, n):
    return (datetime.fromisoformat(day) + timedelta(days=n)).date().isoformat()


def nan_to_none(x):
    if x is None:
        return None
    try:
        return None if pd.isna(x) else x
    except (TypeError, ValueError):
        return x


# ------------------------------------------------------------------ log
def load_log():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=LOG_COLS)
    log = pd.read_csv(LOG_FILE, dtype={'date': str, 'game_id': str, 'home_id': str, 'away_id': str})
    for c in LOG_COLS:
        if c not in log.columns:
            log[c] = np.nan
    for c in ['home', 'away', 'start', 'model_version', 'source']:
        log[c] = log[c].astype(object)
    return log[LOG_COLS]


def save_log(log):
    log = log.copy()
    for c in INT_COLS:
        log[c] = pd.to_numeric(log[c], errors='coerce').round().astype('Int64')
    log.sort_values(['date', 'start', 'game_id'], kind='stable').to_csv(LOG_FILE, index=False)


def fill_results(log, games):
    """Final scores and DraftKings closing lines for logged games, from the stored game tables."""
    g = games.set_index('game_id')
    need = log['home_won'].isna() | log['close_home_spread'].isna() & log['close_home_ml'].isna()
    filled = 0
    for i in log.index[need]:
        gid = log.at[i, 'game_id']
        if gid not in g.index:
            continue
        row = g.loc[gid]
        if pd.isna(row['home_score']):
            continue
        log.at[i, 'home_score'] = row['home_score']
        log.at[i, 'away_score'] = row['away_score']
        log.at[i, 'periods'] = row['periods']
        log.at[i, 'home_won'] = int(row['home_score'] > row['away_score'])
        for col, src in CLOSE_MAP.items():
            log.at[i, col] = row.get(src)
        filled += 1
    print(f'filled in {filled} results')
    return log


# ------------------------------------------------------------------ pricing
def price(p, line):
    """Model chances for each bet on a line. `p` is an Engine projection."""
    out = {'home_win_prob': M.win_prob(p['margin'], p['margin_sd'])}
    out['away_win_prob'] = 1 - out['home_win_prob']
    if line and line.get('home_spread') is not None:
        hc, push, ac = M.cover_prob(p['margin'], p['cover_sd'], line['home_spread'])
        out.update(home_cover_prob=hc, away_cover_prob=ac, spread_push_prob=push)
    if line and line.get('total') is not None:
        ov, push, un = M.over_prob(p['total'], p['over_sd'], line['total'])
        out.update(over_prob=ov, under_prob=un, total_push_prob=push)
    return out


def log_row(day, ev, p, probs, line, source=SOURCE):
    line = line or {}
    r = {'date': day, 'game_id': ev['game_id'], 'start': ev['start'],
         'home': ev['home_short'], 'away': ev['away_short'], 'home_id': ev['home_id'], 'away_id': ev['away_id'],
         'neutral': ev['neutral'], 'home_ap': ev.get('home_ap'), 'away_ap': ev.get('away_ap'),
         'home_pts': round(p['home_pts'], 1), 'away_pts': round(p['away_pts'], 1),
         'margin': round(p['margin'], 2), 'total_proj': round(p['total'], 1),
         'margin_sd': round(p['margin_sd'], 2), 'total_sd': round(p['total_sd'], 2),
         'cover_sd': round(p['cover_sd'], 2), 'over_sd': round(p['over_sd'], 2),
         'home_ml': line.get('home_ml'), 'away_ml': line.get('away_ml'),
         'home_spread': line.get('home_spread'), 'home_spread_odds': line.get('home_spread_odds'),
         'away_spread_odds': line.get('away_spread_odds'), 'total_line': line.get('total'),
         'over_odds': line.get('over_odds'), 'under_odds': line.get('under_odds'),
         'model_version': MODEL_VERSION, 'source': source}
    for k, v in probs.items():
        r[k] = round(v, 4)
    return r


def team_json(ev, side, eng, ranks, confs):
    tid = ev[f'{side}_id']
    c = confs.get(tid, {})
    out = {'id': tid, 'name': ev[f'{side}_name'], 'short': ev[f'{side}_short'], 'abbr': ev[f'{side}_abbr'],
           'logo': ev.get(f'{side}_logo'), 'ap_rank': ev.get(f'{side}_ap'),
           'conf': c.get('conf'), 'record': c.get('record'), 'conf_record': c.get('conf_record')}
    if tid in ranks.index:
        t = ranks.loc[tid]
        out.update(rank=int(t['rank']), adj_o=round(float(t['adj_o']), 1), adj_d=round(float(t['adj_d']), 1),
                   adj_t=round(float(t['adj_t']), 1), net=round(float(t['net']), 1), games=int(t['games']))
    return out


def write_history(log):
    os.makedirs(SITE_DATA, exist_ok=True)
    cols = [c for c in LOG_COLS if c not in ('home_id', 'away_id')]
    recs = [{k: nan_to_none(v) for k, v in r.items()} for r in log[cols].to_dict(orient='records')]
    with open(os.path.join(SITE_DATA, 'history.json'), 'w') as f:
        json.dump(recs, f, separators=(',', ':'), default=lambda x: x.item() if hasattr(x, 'item') else str(x))


def write_rankings(eng, games, day, confs):
    names = {}
    cur = games[games['season'] == espn.season_of(day)]
    for s in ('home', 'away'):
        for tid, n, ab, conf in cur[[f'{s}_id', f'{s}_short', f'{s}_abbr', f'{s}_conf']].itertuples(index=False):
            names[tid] = (n, ab, conf)
    # Win-loss record this season (games against anyone)
    rec = {}
    for h, a, hs, as_ in cur[['home_id', 'away_id', 'home_score', 'away_score']].itertuples(index=False):
        if pd.isna(hs):
            continue
        rec.setdefault(h, [0, 0])[0 if hs > as_ else 1] += 1
        rec.setdefault(a, [0, 0])[0 if as_ > hs else 1] += 1
    rk = eng.rankings()
    out = []
    conf_net = {}
    for tid, t in rk.iterrows():
        n = names.get(tid)
        if n is None:
            continue
        w, l = rec.get(tid, [0, 0])
        c = confs.get(tid, {})
        out.append({'id': tid, 'rank': int(t['rank']), 'team': n[0], 'abbr': n[1], 'conf': c.get('conf'),
                    'record': c.get('record') or f'{w}-{l}', 'conf_record': c.get('conf_record'),
                    'net': round(float(t['net']), 2), 'adj_o': round(float(t['adj_o']), 1),
                    'adj_d': round(float(t['adj_d']), 1), 'adj_t': round(float(t['adj_t']), 1),
                    'games': int(t['games'])})
    # Conferences, strongest (average net rating) first
    for t in out:
        if t['conf']:
            conf_net.setdefault(t['conf'], []).append(t['net'])
    conf_list = sorted(({'conf': k, 'teams': len(v), 'avg_net': round(sum(v) / len(v), 2)} for k, v in conf_net.items()),
                       key=lambda c: -c['avg_net'])
    with open(os.path.join(SITE_DATA, 'rankings.json'), 'w') as f:
        json.dump({'date': day, 'data_through': eng.data_through, 'conferences': conf_list, 'teams': out},
                  f, separators=(',', ':'))


# ------------------------------------------------------------------ main
def run(day=None):
    today = day or et_today()
    # Re-fetch the last three days: late finishes, corrected box scores, final closing lines
    store.update([shift(today, -k) for k in (3, 2, 1)])
    games = store.load_games()
    log = fill_results(load_log(), games)

    sb = espn.scoreboard(today)
    events = sb.get('events', [])
    print(f'{len(events)} games on {today}')
    eng = Engine(today, games)
    ranks = eng.rankings()
    try:
        confs = espn.conferences()
    except Exception as e:     # standings down: the page just loses its conference labels
        print(f'conference lookup failed: {e!r}')
        confs = {}
    out = []
    for e in events:
        ev = espn.event_basics(e)
        c = e['competitions'][0]
        for x in c['competitors']:
            ev[f"{x['homeAway']}_ap"] = (x.get('curatedRank') or {}).get('current')
            if ev[f"{x['homeAway']}_ap"] in (None, 99):
                ev[f"{x['homeAway']}_ap"] = None
        p = eng.project(ev['home_id'], ev['away_id'], ev['neutral'], ev.get('home_conf'), ev.get('away_conf'))
        if not (p['home_rated'] and p['away_rated']):
            continue      # one side isn't Division I: no lines, and too little data to rate it
        line = espn.best_line(c.get('odds'))
        probs = price(p, line)
        state = c['status']['type'].get('state')      # pre / in / post
        out.append({
            'id': ev['game_id'], 'start_utc': ev['start'], 'state': state,
            'status': c['status']['type'].get('shortDetail'),
            'neutral': ev['neutral'], 'conf_game': ev['conf_game'], 'note': ev['note'] or None,
            'home_score': ev['home_score'], 'away_score': ev['away_score'],
            'home': team_json(ev, 'home', eng, ranks, confs), 'away': team_json(ev, 'away', eng, ranks, confs),
            'proj': {k: round(v, 3) if isinstance(v, float) else v for k, v in p.items()},
            'odds': line,
        })
        if state == 'pre' and c['status']['type']['name'] != 'STATUS_POSTPONED':
            row = log_row(today, ev, p, probs, line)
            log = log[log['game_id'] != ev['game_id']]
            log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)

    save_log(log)
    log = load_log()
    os.makedirs(SITE_DATA, exist_ok=True)
    today_json = {'date': today, 'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  'model_version': MODEL_VERSION, 'data_through': eng.data_through,
                  'hca': round(float(eng.ratings.hca), 3), 'games': out}
    with open(os.path.join(SITE_DATA, 'today.json'), 'w') as f:
        json.dump(today_json, f, indent=1, default=nan_to_none)
    write_history(log)
    write_rankings(eng, games, today, confs)
    print(f'wrote {len(out)} games to docs/data/today.json')


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv) > 1 else None)
