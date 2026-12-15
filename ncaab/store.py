"""Downloads finished games from ESPN and keeps the season tables in data/.

data/games/{season}.csv          one row per finished game: teams, venue, score, both box scores
                                 and the closing line (DraftKings, else ESPN's consensus)
data/players/{season}.csv.gz     one row per player per game (minutes, points, box stats)
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date, timedelta

import pandas as pd

from . import espn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
BOX_COLS = ['fgm', 'fga', 'tpm', 'tpa', 'ftm', 'fta', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf']
LINE_COLS = ['book', 'home_ml', 'away_ml', 'home_spread', 'home_spread_odds', 'away_spread_odds', 'total',
             'over_odds', 'under_odds', 'open_home_ml', 'open_away_ml', 'open_home_spread', 'open_total']


def games_path(season):
    return os.path.join(DATA, 'games', f'{season}.csv')


def players_path(season):
    return os.path.join(DATA, 'players', f'{season}.csv.gz')


def season_dates(season, until=None):
    d, end = Date(season - 1, 11, 1), Date(season, 4, 15)
    if until:
        end = min(end, Date.fromisoformat(until))
    while d <= end:
        yield d.isoformat()
        d += timedelta(days=1)


def fetch_game(ev, day):
    """Scoreboard event -> (game row, player rows), or None if it isn't a finished game."""
    g = espn.event_basics(ev)
    if not g['completed'] or g['home_score'] is None:
        return None
    try:
        s = espn.summary(g['game_id'])
    except RuntimeError as e:   # ESPN can't serve a few old games: keep the score, skip the box
        print(f'  no summary for {g["game_id"]} ({g["away_name"]} at {g["home_name"]}, {day})', flush=True)
        s = {}
    box = espn.team_box(s)
    g['date'] = day
    g['season'] = espn.season_of(day)
    for side in ('home', 'away'):
        b = box.get(g[f'{side}_id'], {})
        for c in BOX_COLS:
            g[f'{side}_{c}'] = b.get(c)
    line = espn.best_line(s.get('pickcenter')) or {}
    for c in LINE_COLS:
        g[f'line_{c}'] = line.get(c)
    players = espn.player_box(s)
    for p in players:
        p['game_id'] = g['game_id']
        p['date'] = day
    return g, players


def _safe_fetch(job):
    try:
        return fetch_game(*job)
    except Exception as e:      # one malformed game must not stop the download
        print(f'  skipped game {job[0].get("id")} on {job[1]}: {e!r}', flush=True)
        return None


def fetch_days(days, workers=12):
    jobs = []
    for day in days:
        for ev in espn.scoreboard(day).get('events', []):
            jobs.append((ev, day))
    games, players = [], []
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(_safe_fetch, jobs):
            if res:
                games.append(res[0])
                players.extend(res[1])
    return pd.DataFrame(games), pd.DataFrame(players)


def _merge_save(season, games, players):
    os.makedirs(os.path.dirname(games_path(season)), exist_ok=True)
    os.makedirs(os.path.dirname(players_path(season)), exist_ok=True)
    if os.path.exists(games_path(season)):
        old = pd.read_csv(games_path(season), dtype={'game_id': str, 'home_id': str, 'away_id': str})
        games = pd.concat([old[~old.game_id.isin(games.get('game_id', pd.Series(dtype=str)))], games])
    if os.path.exists(players_path(season)) and len(players):
        old = pd.read_csv(players_path(season), dtype={'game_id': str, 'team_id': str, 'player_id': str})
        players = pd.concat([old[~old.game_id.isin(players.game_id)], players])
    elif os.path.exists(players_path(season)):
        players = pd.read_csv(players_path(season), dtype={'game_id': str, 'team_id': str, 'player_id': str})
    games = games.drop_duplicates('game_id').sort_values(['date', 'start', 'game_id'])
    games.to_csv(games_path(season), index=False)
    if len(players):
        players = players.sort_values(['date', 'game_id', 'team_id']).drop_duplicates(['game_id', 'player_id'])
        players.to_csv(players_path(season), index=False, compression='gzip')
    return games


def backfill_season(season, until=None):
    days = list(season_dates(season, until))
    games, players = [], []
    for i in range(0, len(days), 14):  # two weeks at a time, so progress shows
        g, p = fetch_days(days[i:i + 14])
        games.append(g)
        players.append(p)
        print(f'  {season}: {days[i]} .. {days[min(i + 13, len(days) - 1)]}  {len(g)} games', flush=True)
    g = pd.concat(games, ignore_index=True)
    p = pd.concat(players, ignore_index=True)
    return _merge_save(season, g, p)


def update(days):
    """Adds (or refreshes) the finished games on the given dates."""
    by_season = {}
    for d in days:
        by_season.setdefault(espn.season_of(d), []).append(d)
    for season, ds in by_season.items():
        g, p = fetch_days(ds)
        if len(g):
            _merge_save(season, g, p)
        print(f'added {len(g)} games for {", ".join(ds)}')


def load_games(seasons=None):
    files = sorted(os.listdir(os.path.join(DATA, 'games')))
    dfs = []
    for f in files:
        s = int(f[:4])
        if seasons is None or s in seasons:
            dfs.append(pd.read_csv(os.path.join(DATA, 'games', f),
                                   dtype={'game_id': str, 'home_id': str, 'away_id': str,
                                          'home_conf': str, 'away_conf': str}))
    return pd.concat(dfs, ignore_index=True)


def load_players(seasons=None):
    files = sorted(os.listdir(os.path.join(DATA, 'players')))
    dfs = []
    for f in files:
        s = int(f[:4])
        if seasons is None or s in seasons:
            d = pd.read_csv(os.path.join(DATA, 'players', f),
                            dtype={'game_id': str, 'team_id': str, 'player_id': str},
                            usecols=['game_id', 'date', 'team_id', 'player_id', 'name', 'starter', 'min', 'pts'])
            d['season'] = s
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


if __name__ == '__main__':
    # python -m ncaab.store backfill 2012 2027 [UNTIL]
    if sys.argv[1] == 'backfill':
        a, b = int(sys.argv[2]), int(sys.argv[3])
        until = sys.argv[4] if len(sys.argv) > 4 else None
        for s in range(a, b + 1):
            if os.path.exists(games_path(s)) and s < b:
                print(f'{s} already downloaded')
                continue
            backfill_season(s, until)
