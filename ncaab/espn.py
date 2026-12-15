"""ESPN's free men's college basketball API: schedules, box scores and DraftKings odds."""
import time
from functools import lru_cache

import requests

BASE = 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball'
SCOREBOARD = f'{BASE}/scoreboard'
SUMMARY = f'{BASE}/summary'
D1 = 50  # ESPN's group id for all of Division I

_session = requests.Session()
_session.headers['User-Agent'] = 'ncaab-model/1.0'


def get(url, params=None, tries=7):
    for i in range(tries):
        try:
            r = _session.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
        except (requests.RequestException, ValueError):
            pass
        time.sleep(min(3 * 2 ** i, 60))
    raise RuntimeError(f'ESPN request failed: {url} {params}')


def scoreboard(date):
    """Every game involving a Division I team on a date (YYYY-MM-DD, US Eastern)."""
    return get(SCOREBOARD, {'dates': date.replace('-', ''), 'groups': D1, 'limit': 1000})


@lru_cache(maxsize=4)
def scoreboard_cached(date):
    return scoreboard(date)


def summary(event_id):
    return get(SUMMARY, {'event': event_id})


def season_of(date):
    """ESPN names a season by the year it ends: games from Nov 2026 to Apr 2027 are 2027."""
    y, m = int(date[:4]), int(date[5:7])
    return y + 1 if m >= 7 else y


# ---------------------------------------------------------------- parsing
def _f(x):
    try:
        return float(str(x).replace('+', ''))
    except (TypeError, ValueError):
        return None


def _num(x):
    if x in (None, '', 'OFF'):
        return None
    if x == 'EVEN':
        return 100.0
    return _f(str(x).lstrip('ou'))


def event_basics(ev):
    """Scoreboard event -> dict of ids, teams, venue and status (no box score)."""
    c = ev['competitions'][0]
    out = {
        'game_id': ev['id'],
        'start': ev.get('date'),
        'neutral': int(bool(c.get('neutralSite'))),
        'conf_game': int(bool(c.get('conferenceCompetition'))),
        'season_type': (ev.get('season') or {}).get('type'),
        'status': c['status']['type']['name'],
        'completed': bool(c['status']['type'].get('completed')),
        'periods': c['status'].get('period'),
        'note': '; '.join(n.get('headline', '') for n in c.get('notes') or []),
        'venue_city': ((c.get('venue') or {}).get('address') or {}).get('city'),
        'venue_state': ((c.get('venue') or {}).get('address') or {}).get('state'),
    }
    for x in c['competitors']:
        s = x['homeAway']
        t = x['team']
        out[f'{s}_id'] = t['id']
        out[f'{s}_name'] = t.get('displayName') or t.get('location')
        out[f'{s}_short'] = t.get('shortDisplayName') or t.get('abbreviation')
        out[f'{s}_abbr'] = t.get('abbreviation')
        out[f'{s}_conf'] = t.get('conferenceId')
        out[f'{s}_score'] = _f(x.get('score'))
        out[f'{s}_logo'] = t.get('logo')
    return out


BOX = {  # ESPN team box score label -> our column(s)
    'fieldGoalsMade-fieldGoalsAttempted': ('fgm', 'fga'),
    'threePointFieldGoalsMade-threePointFieldGoalsAttempted': ('tpm', 'tpa'),
    'freeThrowsMade-freeThrowsAttempted': ('ftm', 'fta'),
    'offensiveRebounds': ('oreb',),
    'defensiveRebounds': ('dreb',),
    'assists': ('ast',),
    'steals': ('stl',),
    'blocks': ('blk',),
    'totalTurnovers': ('tov',),
    'turnovers': ('tov_player',),
    'fouls': ('pf',),
}


def team_box(summ):
    """{team_id: {fgm, fga, ...}} from a game summary."""
    out = {}
    for t in (summ.get('boxscore') or {}).get('teams', []):
        row = {}
        for s in t.get('statistics', []):
            cols = BOX.get(s.get('name'))
            if not cols:
                continue
            parts = str(s.get('displayValue', '')).split('-')
            for col, v in zip(cols, parts):
                row[col] = _f(v)
        if 'tov' not in row and 'tov_player' in row:
            row['tov'] = row['tov_player']
        row.pop('tov_player', None)
        out[t['team']['id']] = row
    return out


PLAYER_COLS = ['min', 'pts', 'fgm', 'fga', 'tpm', 'tpa', 'ftm', 'fta', 'reb', 'ast', 'tov', 'stl', 'blk',
               'oreb', 'dreb', 'pf']
_PMAP = {'MIN': ['min'], 'PTS': ['pts'], 'FG': ['fgm', 'fga'], '3PT': ['tpm', 'tpa'], 'FT': ['ftm', 'fta'],
         'REB': ['reb'], 'AST': ['ast'], 'TO': ['tov'], 'STL': ['stl'], 'BLK': ['blk'], 'OREB': ['oreb'],
         'DREB': ['dreb'], 'PF': ['pf']}


def player_box(summ):
    """[{team_id, player_id, name, starter, min, pts, ...}] for everyone who played."""
    rows = []
    for t in (summ.get('boxscore') or {}).get('players', []):
        for block in t.get('statistics', [])[:1]:
            names = block.get('names') or block.get('labels') or []
            for a in block.get('athletes', []):
                if a.get('didNotPlay') or not a.get('stats') or not (a.get('athlete') or {}).get('id'):
                    continue
                r = {'team_id': t['team']['id'], 'player_id': a['athlete']['id'],
                     'name': a['athlete'].get('displayName'), 'starter': int(bool(a.get('starter')))}
                for lab, val in zip(names, a['stats']):
                    for col, v in zip(_PMAP.get(lab, []), str(val).split('-')):
                        r[col] = _f(v)
                rows.append(r)
    return rows


def parse_line(o):
    """One ESPN odds/pickcenter block -> flat dict of closing and opening lines (home perspective)."""
    def blk(market, side, which):
        return (((o.get(market) or {}).get(side) or {}).get(which)) or {}
    out = {'book': (o.get('provider') or {}).get('name')}
    for which in ('close', 'open'):
        p = '' if which == 'close' else 'open_'
        out[p + 'home_ml'] = _num(blk('moneyline', 'home', which).get('odds'))
        out[p + 'away_ml'] = _num(blk('moneyline', 'away', which).get('odds'))
        out[p + 'home_spread'] = _num(blk('pointSpread', 'home', which).get('line'))
        out[p + 'home_spread_odds'] = _num(blk('pointSpread', 'home', which).get('odds'))
        out[p + 'away_spread_odds'] = _num(blk('pointSpread', 'away', which).get('odds'))
        out[p + 'total'] = _num(blk('total', 'over', which).get('line'))
        out[p + 'over_odds'] = _num(blk('total', 'over', which).get('odds'))
        out[p + 'under_odds'] = _num(blk('total', 'under', which).get('odds'))
    # Older games (and other providers) carry only the flat fields
    h, a = o.get('homeTeamOdds') or {}, o.get('awayTeamOdds') or {}
    if out['home_ml'] is None:
        out['home_ml'] = _num(h.get('moneyLine'))
        out['away_ml'] = _num(a.get('moneyLine'))
    if out['home_spread'] is None and o.get('spread') is not None:
        # ESPN's flat 'spread' is the home team's line
        out['home_spread'] = _f(o.get('spread'))
        out['home_spread_odds'] = _num(h.get('spreadOdds'))
        out['away_spread_odds'] = _num(a.get('spreadOdds'))
    if out['total'] is None and o.get('overUnder') is not None:
        out['total'] = _f(o.get('overUnder'))
        out['over_odds'] = _num(o.get('overOdds'))
        out['under_odds'] = _num(o.get('underOdds'))
    return out


BOOK_PRIORITY = ['DraftKings', 'ESPN BET', 'consensus', 'teamrankings', 'numberfire', 'Caesars', 'William Hill']


def best_line(blocks):
    """One line from a list of provider blocks: DraftKings first, then the consensus. Older games
    split the markets across providers, so each missing market is filled from the next one."""
    lines = [parse_line(o) for o in blocks or []]
    if not lines:
        return None
    rank = lambda l: BOOK_PRIORITY.index(l['book']) if l['book'] in BOOK_PRIORITY else 99
    lines.sort(key=rank)
    out = dict(lines[0])
    groups = [('home_ml', 'away_ml'), ('home_spread', 'home_spread_odds', 'away_spread_odds'),
              ('total', 'over_odds', 'under_odds')]
    for g in groups:
        for p in ('', 'open_'):
            if out.get(p + g[0]) is None:
                for l in lines[1:]:
                    if l.get(p + g[0]) is not None:
                        out.update({p + k: l.get(p + k) for k in g})
                        break
    if all(out.get(k) is None for k in ('home_ml', 'home_spread', 'total')):
        return None
    return out


STANDINGS = 'https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/standings'
CONF_SHORT = {
    'Atlantic Coast Conference': 'ACC', 'Southeastern Conference': 'SEC', 'Big Ten Conference': 'Big Ten',
    'Big 12 Conference': 'Big 12', 'Big East Conference': 'Big East', 'Pac-12 Conference': 'Pac-12',
    'American Conference': 'American', 'American Athletic Conference': 'American', 'Atlantic 10 Conference': 'A-10',
    'Mountain West Conference': 'MWC', 'West Coast Conference': 'WCC', 'Missouri Valley Conference': 'MVC',
    'Atlantic Sun Conference': 'ASUN', 'America East Conference': 'Am. East', 'Big Sky Conference': 'Big Sky',
    'Big South Conference': 'Big South', 'Big West Conference': 'Big West', 'Coastal Athletic Association': 'CAA',
    'Conference USA': 'C-USA', 'Horizon League': 'Horizon', 'Ivy League': 'Ivy', 'Metro Atlantic Athletic Conference': 'MAAC',
    'Mid-American Conference': 'MAC', 'Mid-Eastern Athletic Conference': 'MEAC', 'Northeast Conference': 'NEC',
    'Ohio Valley Conference': 'OVC', 'Patriot League': 'Patriot', 'Southern Conference': 'SoCon',
    'Southland Conference': 'Southland', 'Southwestern Athletic Conference': 'SWAC', 'Summit League': 'Summit',
    'Sun Belt Conference': 'Sun Belt', 'United Athletic Conference': 'UAC', 'Western Athletic Conference': 'WAC',
}


def conf_short(name):
    return CONF_SHORT.get(name) or (name or '').replace(' Conference', '').strip()


def conferences():
    """{team_id: {conf, conf_name, conf_id, record, conf_record}} for every Division I team,
    from ESPN's current standings."""
    d = get(STANDINGS)
    out = {}
    for c in d.get('children', []):
        for e in (c.get('standings') or {}).get('entries', []):
            stats = {s.get('type'): s.get('displayValue') for s in e.get('stats', [])}
            out[e['team']['id']] = {'conf': conf_short(c.get('name')), 'conf_name': c.get('name'),
                                    'conf_id': c.get('id'), 'record': stats.get('total'),
                                    'conf_record': stats.get('vsconf')}
    return out
