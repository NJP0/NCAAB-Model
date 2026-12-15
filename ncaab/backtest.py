"""Walk-forward backtest: every game is predicted from ratings fit only on games before its date
(and a prior built only from earlier seasons), then compared with the result and the closing line.

    python -m ncaab.backtest            # default settings, all seasons
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import ratings as R
from . import store


def walk(g, cfg, seasons=None, quiet=False, rp=None, finals=None, mkt=None):
    """Pre-game projections for every game in `g` (a prepared table, see ratings.prepare).

    mkt: optional (lam, half_life) to also compute 'p_adj', the market adjustment learned from
    earlier games' closing lines (see ratings.fit_market_adjust).

    rp: optional RosterPrior; finals: optional dict filled with each season's final ratings table."""
    prior, mu0, hca0, mut0, last = R.EMPTY_PRIOR, None, None, None, None
    out = []
    for season in sorted(g['season'].unique()):
        gs = g[g['season'] == season]
        t0 = time.time()
        if seasons is None or season in seasons:
            raw = pd.Series(np.nan, index=gs.index)
            rawt = pd.Series(np.nan, index=gs.index)
            for d, today in gs.groupby('date', sort=True):
                past = gs[gs['date'] < d]
                pr = rp.prior(season, d, last, prior) if (rp is not None and last is not None) else prior
                r = R.fit(past, today['ord'].iloc[0], pr, cfg, mu0, hca0, mut0)
                hi = today['home_team'].map(lambda t: r.idx(t)).to_numpy()
                ai = today['away_team'].map(lambda t: r.idx(t)).to_numpy()
                loc = today['loc'].to_numpy()
                eh = r.mu + r.O[hi] + r.D[ai] + r.hca * loc
                ea = r.mu + r.O[ai] + r.D[hi] - r.hca * loc
                pace = r.mu_t + r.T[hi] + r.T[ai]
                gp = r.games
                raw.loc[today.index] = (eh - ea) * pace / 100
                rawt.loc[today.index] = (eh + ea) * pace / 100
                adj_h = adj_a = tadj_h = tadj_a = np.zeros(len(today))
                if mkt is None and cfg.mkt_lam > 0:
                    mkt = (cfg.mkt_lam, cfg.mkt_half_life)
                if mkt is not None:
                    pp = past.assign(raw_margin=raw.loc[past.index], raw_total=rawt.loc[past.index])
                    adj, _ = R.fit_market_adjust(pp, today['ord'].iloc[0], *mkt)
                    adj_h = today['home_team'].map(lambda t: adj.get(t, 0.0)).to_numpy()
                    adj_a = today['away_team'].map(lambda t: adj.get(t, 0.0)).to_numpy()
                    tadj, _ = R.fit_market_adjust(pp, today['ord'].iloc[0], *mkt, kind='total')
                    tadj_h = today['home_team'].map(lambda t: tadj.get(t, 0.0)).to_numpy()
                    tadj_a = today['away_team'].map(lambda t: tadj.get(t, 0.0)).to_numpy()
                out.append(pd.DataFrame({
                    'p_adj': adj_h - adj_a, 'p_tadj': tadj_h + tadj_a,
                    'game_id': today['game_id'].to_numpy(),
                    'p_home': eh * pace / 100, 'p_away': ea * pace / 100, 'p_pace': pace,
                    'home_net': r.O[hi] - r.D[hi], 'away_net': r.O[ai] - r.D[ai],
                    'home_gp': today['home_team'].map(lambda t: gp.get(t, 0)).to_numpy(),
                    'away_gp': today['away_team'].map(lambda t: gp.get(t, 0)).to_numpy(),
                    'mu': r.mu, 'hca': r.hca,
                }))
        lastday = gs['ord'].max() + 1
        pr = rp.prior(season, '9999', last, prior) if (rp is not None and last is not None) else prior
        final = R.fit(gs, lastday, pr, cfg, mu0, hca0, mut0)
        last = final.table()
        if finals is not None:
            finals[season] = last
        prior = R.next_prior(final, cfg)
        mu0, hca0, mut0 = final.mu, final.hca, final.mu_t
        if not quiet:
            print(f'  {season}: {len(gs)} games, {time.time() - t0:.1f}s  mu={final.mu:.1f} hca={final.hca:.2f} '
                  f'pace={final.mu_t:.1f}', flush=True)
    p = pd.concat(out, ignore_index=True)
    p = g.merge(p, on='game_id')
    p['p_margin'] = p['p_home'] - p['p_away']
    p['p_total'] = p['p_home'] + p['p_away']
    return p


def report(p, label=''):
    """Accuracy summary. Margin/total errors for every game; market comparisons where a line exists."""
    p = p[(p['home_team'] != R.NOND1) & (p['away_team'] != R.NOND1) & p['has_box']]
    e = p['margin'] - p['p_margin']
    et = p['total'] - p['p_total']
    out = {'label': label, 'games': len(p), 'margin_rmse': np.sqrt((e ** 2).mean()), 'margin_mae': e.abs().mean(),
           'total_rmse': np.sqrt((et ** 2).mean())}
    sd = out['margin_rmse']
    pw = norm.cdf(p['p_margin'] / sd).clip(1e-4, 1 - 1e-4)
    y = (p['margin'] > 0).astype(float)
    out['logloss'] = -(y * np.log(pw) + (1 - y) * np.log(1 - pw)).mean()
    out['accuracy'] = ((pw > 0.5) == (y == 1)).mean()
    m = p[p['line_home_spread'].notna()]
    if len(m):
        mk = -m['line_home_spread']
        out['n_lines'] = len(m)
        out['line_rmse'] = np.sqrt(((m['margin'] - mk) ** 2).mean())
        out['model_rmse_same'] = np.sqrt(((m['margin'] - m['p_margin']) ** 2).mean())
        # Against the spread: bet the side the model prefers (no pushes counted)
        side = np.sign(m['p_margin'] - mk)
        res = np.sign(m['margin'] - mk)
        ok = (res != 0) & (side != 0)
        out['ats'] = (side[ok] == res[ok]).mean()
        big = ok & ((m['p_margin'] - mk).abs() >= 3)
        out['ats_3pt'] = (side[big] == res[big]).mean()
        out['n_3pt'] = int(big.sum())
    t = p[p['line_total'].notna()]
    if len(t):
        out['tline_rmse'] = np.sqrt(((t['total'] - t['line_total']) ** 2).mean())
        out['tmodel_rmse_same'] = np.sqrt(((t['total'] - t['p_total']) ** 2).mean())
        side = np.sign(t['p_total'] - t['line_total'])
        res = np.sign(t['total'] - t['line_total'])
        ok = (res != 0) & (side != 0)
        out['ou'] = (side[ok] == res[ok]).mean()
    return out


def fit_calibration(p):
    """Linear correction of the raw projections and the spread of the results around them,
    from walk-forward predictions (D1 vs D1 games)."""
    from scipy.optimize import minimize
    q = p[(p['home_team'] != R.NOND1) & (p['away_team'] != R.NOND1) & p['p_margin'].notna() & p['has_box']].copy()
    # Margin: least squares through the origin plus intercept; total: same
    X = np.column_stack([np.ones(len(q)), q['p_margin'], q['p_adj']])
    m_a, m_b, m_c = np.linalg.lstsq(X, q['margin'].to_numpy(), rcond=None)[0]
    X = np.column_stack([np.ones(len(q)), q['p_total'], q['p_tadj']])
    t_a, t_b, t_c = np.linalg.lstsq(X, q['total'].to_numpy(), rcond=None)[0]
    q['cm'] = m_a + m_b * q['p_margin'] + m_c * q['p_adj']
    q['ct'] = t_a + t_b * q['p_total'] + t_c * q['p_tadj']
    gp = np.minimum(q['home_gp'], q['away_gp']).to_numpy()
    rm = (q['margin'] - q['cm']).to_numpy()
    rt = (q['total'] - q['ct']).to_numpy()
    ct = q['ct'].to_numpy()

    # Normal likelihood with variance shrinking as teams play more games
    def nll_m(x):
        s0, s1, k = x
        var = s0 ** 2 + s1 ** 2 / (gp + abs(k) + 0.5)
        return 0.5 * np.mean(np.log(var) + rm ** 2 / var)
    sm = minimize(nll_m, [10.5, 15.0, 2.0], method='Nelder-Mead', options={'maxiter': 4000}).x
    k = abs(sm[2]) + 0.5

    def nll_t(x):
        s0, s1 = x
        var = (s0 * ct / 140) ** 2 + s1 ** 2 / (gp + k)
        return 0.5 * np.mean(np.log(var) + rt ** 2 / var)
    st = minimize(nll_t, [15.0, 15.0], method='Nelder-Mead', options={'maxiter': 4000}).x
    return {'m_a': float(m_a), 'm_b': float(m_b), 'm_c': float(m_c), 't_a': float(t_a), 't_b': float(t_b), 't_c': float(t_c),
            'sd_m0': float(abs(sm[0])), 'sd_m1': float(abs(sm[1])), 'sd_k': float(k),
            'sd_t0': float(abs(st[0])), 'sd_t1': float(abs(st[1])), 'games': int(len(q))}


def fit_line_spread(q):
    """How much wider than the result spread to make the curve when pricing a bet against the
    book's line. The line already knows most of what the model knows, so a gap between the
    model and the line is worth less than the raw error suggests. Fit by maximum likelihood on
    whether the home side covered / the game went over (pushes left out). `q` is calibrated."""
    from scipy.optimize import minimize_scalar

    def fit(x, y):
        def nll(k):
            pr = norm.cdf(k * x).clip(1e-6, 1 - 1e-6)
            return -(y * np.log(pr) + (1 - y) * np.log(1 - pr)).mean()
        return 1 / minimize_scalar(nll, bounds=(0.05, 2.0), method='bounded').x

    d = q[q['line_home_spread'].notna()]
    res = d['margin'] + d['line_home_spread']
    d, res = d[res != 0], res[res != 0]
    cover = fit(((d['p_margin'] + d['line_home_spread']) / d['sd_m']).to_numpy(), (res > 0).to_numpy(float))
    d = q[q['line_total'].notna()]
    res = d['total'] - d['line_total']
    d, res = d[res != 0], res[res != 0]
    over = fit(((d['p_total'] - d['line_total']) / d['sd_t']).to_numpy(), (res > 0).to_numpy(float))
    return {'cover_sd_mult': float(cover), 'over_sd_mult': float(over)}


def apply_calibration(p, cal):
    from .engine import calibrate, margin_sd, total_sd
    p = p.copy()
    p['p_margin'], p['p_total'] = calibrate(cal, p['p_margin'], p['p_total'], p['p_adj'], p['p_tadj'])
    gp = np.minimum(p['home_gp'], p['away_gp'])
    p['sd_m'] = np.sqrt(cal['sd_m0'] ** 2 + cal['sd_m1'] ** 2 / (gp + cal['sd_k']))
    p['sd_t'] = np.sqrt((cal['sd_t0'] * p['p_total'] / 140) ** 2 + cal['sd_t1'] ** 2 / (gp + cal['sd_k']))
    p['sd_cover'] = p['sd_m'] * cal.get('cover_sd_mult', 1.0)
    p['sd_over'] = p['sd_t'] * cal.get('over_sd_mult', 1.0)
    return p


def load_prepared():
    return R.prepare(store.load_games())


if __name__ == '__main__':
    import json
    import os
    from .engine import CAL_FILE
    g = load_prepared()
    p = walk(g, R.Config())
    if sys.argv[1:] == ['calibrate']:
        cal = fit_calibration(p[p['season'] >= 2012])
        os.makedirs(os.path.dirname(CAL_FILE), exist_ok=True)
        with open(CAL_FILE, 'w') as f:
            json.dump(cal, f, indent=1)
        print(cal)
    for s, ps in p.groupby('season'):
        print(report(ps, s))
    print(report(p[p['season'] >= 2012], 'all'))
