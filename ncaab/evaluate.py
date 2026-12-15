"""Fits the production model files and reports an honest out-of-sample backtest.

Honest test: roster-prior coefficients and calibration are fit on seasons up to TRAIN_END only,
and the model is scored on later seasons. The production files in models/ are then refit on all
seasons.

    python -m ncaab.evaluate
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import backtest as B
from . import model as M
from . import ratings as R
from . import roster, store
from .engine import CAL_FILE, ROSTER_FILE, load_config

TRAIN_END = 2018


def games_for_test(p):
    return p[(p['home_team'] != R.NOND1) & (p['away_team'] != R.NOND1) & p['has_box']]


def betting(q, edges=(0.0, 0.02, 0.03, 0.05, 0.08)):
    """Flat 1-unit bets on every side with edge >= threshold, at the closing line (-110 when
    the odds are missing). Returns rows per market and threshold."""
    rows = []
    for mkt in ('spread', 'total', 'ml'):
        bets = []
        for r in q.itertuples(index=False):
            if mkt == 'spread' and not pd.isna(r.line_home_spread):
                hc, push, ac = M.cover_prob(r.p_margin, r.sd_cover, r.line_home_spread)
                res = np.sign(r.margin + r.line_home_spread)
                for prob, odds, won in ((hc, r.line_home_spread_odds, res), (ac, r.line_away_spread_odds, -res)):
                    odds = -110 if pd.isna(odds) else odds
                    bets.append((prob - M.implied_prob(odds) * (1 - push), odds, won))
            elif mkt == 'total' and not pd.isna(r.line_total):
                ov, push, un = M.over_prob(r.p_total, r.sd_over, r.line_total)
                res = np.sign(r.total - r.line_total)
                for prob, odds, won in ((ov, r.line_over_odds, res), (un, r.line_under_odds, -res)):
                    odds = -110 if pd.isna(odds) else odds
                    bets.append((prob - M.implied_prob(odds) * (1 - push), odds, won))
            elif mkt == 'ml' and not pd.isna(r.line_home_ml) and not pd.isna(r.line_away_ml):
                hw = M.win_prob(r.p_margin, r.sd_m)
                won = 1 if r.margin > 0 else -1
                for prob, odds, w in ((hw, r.line_home_ml, won), (1 - hw, r.line_away_ml, -won)):
                    bets.append((prob - M.implied_prob(odds), odds, w))
        b = pd.DataFrame(bets, columns=['edge', 'odds', 'res'])
        b['profit'] = np.where(b['res'] > 0, b['odds'].map(M.payout), np.where(b['res'] < 0, -1.0, 0.0))
        for e in edges:
            x = b[b['edge'] >= e]
            graded = x[x['res'] != 0]
            rows.append({'market': mkt, 'edge>=': e, 'bets': len(x),
                         'win%': round(100 * (graded['res'] > 0).mean(), 1) if len(graded) else None,
                         'roi%': round(100 * x['profit'].sum() / max(len(x), 1), 1)})
    return pd.DataFrame(rows)


def summary(q, label):
    e = q['margin'] - q['p_margin']
    et = q['total'] - q['p_total']
    pw = norm.cdf(q['p_margin'] / q['sd_m']).clip(1e-6, 1 - 1e-6)
    y = (q['margin'] > 0).astype(float)
    out = {'set': label, 'games': len(q), 'margin_rmse': e.pow(2).mean() ** .5, 'margin_mae': e.abs().mean(),
           'total_rmse': et.pow(2).mean() ** .5, 'win_logloss': -(y * np.log(pw) + (1 - y) * np.log(1 - pw)).mean(),
           'win_acc': ((pw > .5) == (y == 1)).mean()}
    m = q[q['line_home_spread'].notna()]
    out['n_spread'] = len(m)
    out['spread_rmse_model'] = (m['margin'] - m['p_margin']).pow(2).mean() ** .5
    out['spread_rmse_market'] = (m['margin'] + m['line_home_spread']).pow(2).mean() ** .5
    sp = m[(m['margin'] + m['line_home_spread']) != 0]
    pc = norm.cdf((sp['p_margin'] + sp['line_home_spread']) / sp['sd_cover']).clip(1e-6, 1 - 1e-6)
    yc = ((sp['margin'] + sp['line_home_spread']) > 0).astype(float)
    out['cover_logloss (coin .6931)'] = -(yc * np.log(pc) + (1 - yc) * np.log(1 - pc)).mean()
    t = q[q['line_total'].notna()]
    out['total_rmse_model'] = (t['total'] - t['p_total']).pow(2).mean() ** .5
    out['total_rmse_market'] = (t['total'] - t['line_total']).pow(2).mean() ** .5
    ml = q[q['line_home_ml'].notna() & q['line_away_ml'].notna()]
    fair = np.array([M.no_vig(a, b) for a, b in zip(ml['line_home_ml'], ml['line_away_ml'])]).clip(1e-6, 1 - 1e-6)
    pm = norm.cdf(ml['p_margin'] / ml['sd_m']).clip(1e-6, 1 - 1e-6)
    ym = (ml['margin'] > 0).astype(float)
    out['ml_logloss_model'] = -(ym * np.log(pm) + (1 - ym) * np.log(1 - pm)).mean()
    out['ml_logloss_market'] = -(ym * np.log(fair) + (1 - ym) * np.log(1 - fair)).mean()
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main():
    cfg = load_config()
    g = R.prepare(store.load_games())
    P = store.load_players()

    # ---- honest test
    finals = {}
    B.walk(g, cfg, quiet=True, finals=finals)
    coefs = roster.fit_coefs(roster.RosterPrior(P), finals, range(2011, TRAIN_END + 1), games_by_team=g)
    p = games_for_test(B.walk(g, cfg, quiet=True, rp=roster.RosterPrior(P, coefs)))
    train = p[(p['season'] >= 2012) & (p['season'] <= TRAIN_END)]
    cal = B.fit_calibration(train)
    cal.update(B.fit_line_spread(B.apply_calibration(train, cal)))
    print('line spread multipliers (fit through %d):' % TRAIN_END, {k: round(cal[k], 3) for k in ('cover_sd_mult', 'over_sd_mult')})
    q = B.apply_calibration(p, cal)
    test = q[q['season'] > TRAIN_END]
    print(f'\n=== Out of sample: fit through {TRAIN_END}, scored {TRAIN_END + 1}-{test["season"].max()} ===')
    print(pd.DataFrame([summary(test, 'all')]).T.to_string())
    print('\nBy season:')
    print(pd.DataFrame([summary(d, s) for s, d in test.groupby('season')]).set_index('set')[
        ['games', 'margin_rmse', 'total_rmse', 'win_acc', 'spread_rmse_model', 'spread_rmse_market',
         'ml_logloss_model', 'ml_logloss_market']].to_string())
    print('\nBetting at the closing line (flat 1 unit):')
    print(betting(test[test['line_home_spread'].notna() | test['line_total'].notna()]).to_string(index=False))
    test.to_csv(os.path.join(store.ROOT, 'models', 'backtest_oos.csv.gz'), index=False, compression='gzip',
                columns=['game_id', 'date', 'season', 'home_id', 'away_id', 'margin', 'total', 'p_margin', 'p_total',
                         'sd_m', 'sd_t', 'line_home_spread', 'line_total', 'line_home_ml', 'line_away_ml'])

    # ---- production files: everything refit on all seasons
    coefs = roster.fit_coefs(roster.RosterPrior(P), finals, range(2011, int(g['season'].max())), games_by_team=g)
    with open(ROSTER_FILE, 'w') as f:
        json.dump(coefs, f, indent=1)
    p = games_for_test(B.walk(g, cfg, quiet=True, rp=roster.RosterPrior(P, coefs)))
    allp = p[p['season'] >= 2012]
    cal = B.fit_calibration(allp)
    cal.update(B.fit_line_spread(B.apply_calibration(allp, cal)))
    with open(CAL_FILE, 'w') as f:
        json.dump(cal, f, indent=1)
    print('\nproduction calibration:', cal)


if __name__ == '__main__':
    main()
