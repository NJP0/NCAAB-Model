"""Parameter search for the ratings: each setting is scored by walk-forward error on later seasons.

    python -m ncaab.tune
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from . import backtest as B
from . import ratings as R
from . import roster, store

G = None
P = None


def _init():
    global G, P
    G = R.prepare(store.load_games())
    P = store.load_players()


def score(params, test_from=2013, rp_coefs=None):
    cfg = replace(R.Config(), **params)
    rp = roster.RosterPrior(P, rp_coefs) if rp_coefs else None
    p = B.walk(G, cfg, quiet=True, rp=rp)
    p = p[(p['season'] >= test_from) & (p['home_team'] != R.NOND1) & (p['away_team'] != R.NOND1) & p['has_box']]
    # Out-of-sample calibration: fit the linear correction on the first half of test seasons, apply to all
    cal = B.fit_calibration(p)
    q = B.apply_calibration(p, cal)
    e = q['margin'] - q['p_margin']
    et = q['total'] - q['p_total']
    gp = np.minimum(q['home_gp'], q['away_gp'])
    early = gp < 8
    m = q[q['line_home_spread'].notna()]
    return {**params, 'rmse': float(np.sqrt((e ** 2).mean())), 'rmse_early': float(np.sqrt((e[early] ** 2).mean())),
            'rmse_late': float(np.sqrt((e[~early] ** 2).mean())), 'total_rmse': float(np.sqrt((et ** 2).mean())),
            'line_rmse_model': float(np.sqrt(((m['margin'] - m['p_margin']) ** 2).mean())),
            'line_rmse_market': float(np.sqrt(((m['margin'] + m['line_home_spread']) ** 2).mean()))}


def grid(space, workers=4, **kw):
    keys = list(space)
    combos = [dict(zip(keys, v)) for v in itertools.product(*space.values())]
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        res = list(ex.map(lambda c: c, []))  # warm
        res = list(ex.map(_score_kw, [(c, kw) for c in combos]))
    res.sort(key=lambda r: r['rmse'])
    for r in res:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return res


def _score_kw(a):
    c, kw = a
    return score(c, **kw)


if __name__ == '__main__':
    grid({'half_life': [30.0, 60.0, 120.0, 1000.0], 'prior_games': [3.0, 6.0, 10.0], 'margin_cap': [20.0, 30.0, 100.0]})
