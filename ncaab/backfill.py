"""Adds the predictions the daily run would have made on days it didn't run (such as the start of
this season, before the model existed).

For each date, ratings are fit only on games played before that date, and each game is priced
at DraftKings' closing line from ESPN. Rows get source = 'backfill' in prediction_log.csv.

    python -m ncaab.backfill 2026-11-03 2026-12-14
"""
import sys

import pandas as pd

from . import pipeline as P
from . import store
from .engine import Engine


def run(start, end):
    games = store.load_games()
    players = store.load_players()
    log = P.load_log()
    day = start
    added = 0
    while day <= end:
        todays = games[games['date'] == day]
        if len(todays):
            eng = Engine(day, games, players)
            rows = []
            for ev in todays.to_dict(orient='records'):
                if (log['game_id'] == ev['game_id']).any() and \
                        (log.loc[log['game_id'] == ev['game_id'], 'source'] == 'live').any():
                    continue     # never overwrite a live prediction
                p = eng.project(ev['home_id'], ev['away_id'], ev['neutral'], ev.get('home_conf'), ev.get('away_conf'))
                if not (p['home_rated'] and p['away_rated']):
                    continue
                line = {k[5:]: ev[k] for k in ev if k.startswith('line_')}
                line = {k: (None if pd.isna(v) else v) for k, v in line.items()}
                if all(line.get(k) is None for k in ('home_ml', 'home_spread', 'total')):
                    line = None
                rows.append(P.log_row(day, ev, p, P.price(p, line), line, source='backfill'))
            if rows:
                ids = {r['game_id'] for r in rows}
                log = pd.concat([log[~log['game_id'].isin(ids)], pd.DataFrame(rows)], ignore_index=True)
                added += len(rows)
            print(f'{day}: {len(rows)} games', flush=True)
        day = P.shift(day, 1)
    log = P.fill_results(log, games)
    P.save_log(log)
    P.write_history(P.load_log())
    print(f'backfilled {added} games')


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
