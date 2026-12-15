"""Ratings as of a date plus the calibration learned in the backtest -> projected score, margin,
total and their spreads for any matchup."""
import json
import os
from datetime import date as Date

import numpy as np
import pandas as pd

from . import ratings as R
from . import store

CAL_FILE = os.path.join(store.ROOT, 'models', 'calibration.json')


def load_calibration():
    with open(CAL_FILE) as f:
        return json.load(f)


def margin_sd(cal, gp_min):
    """Spread of the actual margin around the projection; wider early in the season."""
    return float(np.sqrt(cal['sd_m0'] ** 2 + cal['sd_m1'] ** 2 / (gp_min + cal['sd_k'])))


def total_sd(cal, gp_min, total):
    return float(np.sqrt((cal['sd_t0'] * total / 140) ** 2 + cal['sd_t1'] ** 2 / (gp_min + cal['sd_k'])))


def calibrate(cal, raw_margin, raw_total, adj=0.0, tadj=0.0):
    """Backtest-fitted linear correction of the raw rating projections, plus the market adjustment."""
    m = cal['m_a'] + cal['m_b'] * raw_margin + cal.get('m_c', 0.0) * adj
    t = cal['t_a'] + cal['t_b'] * raw_total + cal.get('t_c', 0.0) * tadj
    return m, t


ROSTER_FILE = os.path.join(store.ROOT, 'models', 'roster_prior.json')
CONFIG_FILE = os.path.join(store.ROOT, 'models', 'config.json')


def load_config():
    """Tuned rating settings (models/config.json), else the defaults."""
    cfg = R.Config()
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            for k, v in json.load(f).items():
                setattr(cfg, k, v)
    return cfg


class Engine:
    """Fits every season's final ratings in turn (each season's prior is the previous one's
    end-of-season ratings, regressed, then adjusted for roster changes), then the current
    season's ratings as of `day`. The same steps as backtest.walk, so live predictions match
    what was tested."""

    def __init__(self, day, games=None, players=None, cfg=None):
        from .roster import RosterPrior
        self.cfg = cfg or load_config()
        self.cal = load_calibration()
        g = R.prepare(games if games is not None else store.load_games())
        g = g[g['date'] < day]
        rp = None
        if os.path.exists(ROSTER_FILE):
            with open(ROSTER_FILE) as f:
                coefs = json.load(f)
            pl = players if players is not None else store.load_players()
            rp = RosterPrior(pl[pl['date'] < day], coefs)
        season = store.espn.season_of(day)
        prior, mu0, hca0, mut0, last = R.EMPTY_PRIOR, None, None, None, None
        for s in sorted(x for x in g['season'].unique() if x < season):
            gs = g[g['season'] == s]
            pr = rp.prior(s, '9999', last, prior) if (rp is not None and last is not None) else prior
            fin = R.fit(gs, gs['ord'].max() + 1, pr, self.cfg, mu0, hca0, mut0)
            last = fin.table()
            prior = R.next_prior(fin, self.cfg)
            mu0, hca0, mut0 = fin.mu, fin.hca, fin.mu_t
        cur = g[g['season'] == season]
        # Replay the season so far: each earlier game's pre-game projection, which the market
        # adjustment compares with that game's closing line (exactly as backtest.walk does)
        cur = cur.assign(raw_margin=np.nan, raw_total=np.nan)
        for d, todays in cur.groupby('date', sort=True):
            pr = rp.prior(season, d, last, prior) if (rp is not None and last is not None) else prior
            r = R.fit(cur[cur['date'] < d], todays['ord'].iloc[0], pr, self.cfg, mu0, hca0, mut0)
            hi = todays['home_team'].map(r.idx).to_numpy()
            ai = todays['away_team'].map(r.idx).to_numpy()
            loc = todays['loc'].to_numpy()
            pace = r.mu_t + r.T[hi] + r.T[ai]
            cur.loc[todays.index, 'raw_margin'] = ((r.O[hi] + r.D[ai] - r.O[ai] - r.D[hi]) + 2 * r.hca * loc) * pace / 100
            cur.loc[todays.index, 'raw_total'] = (2 * r.mu + r.O[hi] + r.D[ai] + r.O[ai] + r.D[hi]) * pace / 100
        today_ord = Date.fromisoformat(day).toordinal()
        pr = rp.prior(season, day, last, prior) if (rp is not None and last is not None) else prior
        self.ratings = R.fit(cur, today_ord, pr, self.cfg, mu0, hca0, mut0)
        self.adj, self.adj_games, self.tadj = {}, {}, {}
        if self.cfg.mkt_lam > 0:
            self.adj, self.adj_games = R.fit_market_adjust(cur, today_ord, self.cfg.mkt_lam, self.cfg.mkt_half_life)
            self.tadj, _ = R.fit_market_adjust(cur, today_ord, self.cfg.mkt_lam, self.cfg.mkt_half_life, kind='total')
        self.data_through = str(cur['date'].max()) if len(cur) else None
        # Division I teams this season (and last, for teams that haven't played yet)
        recent = g[g['season'] >= season - 1]
        self.d1_ids = set(recent['home_team']) | set(recent['away_team'])
        self.d1_ids.discard(R.NOND1)
        self.cur_ids = (set(cur['home_team']) | set(cur['away_team'])) - {R.NOND1}

    def team(self, tid, conf=None):
        """Rating key for a team: its own if it is Division I (known from this or last season, or
        carrying an ESPN conference id), else the shared non-D1 rating."""
        if tid in self.ratings._ix and (tid in self.d1_ids or (conf is not None and not pd.isna(conf))):
            return tid
        return R.NOND1

    def project(self, home_id, away_id, neutral, home_conf=None, away_conf=None):
        r = self.ratings
        h, a = self.team(home_id, home_conf), self.team(away_id, away_conf)
        ph, pa, pace = r.predict(h, a, 0 if neutral else 1)
        raw_m, raw_t = ph - pa, ph + pa
        adj = self.adj.get(h, 0.0) - self.adj.get(a, 0.0)
        tadj = self.tadj.get(h, 0.0) + self.tadj.get(a, 0.0)
        m, t = calibrate(self.cal, raw_m, raw_t, adj, tadj)
        gp = min(r.games.get(h, 0), r.games.get(a, 0))
        msd, tsd = margin_sd(self.cal, gp), total_sd(self.cal, gp, t)
        return {'cover_sd': msd * self.cal.get('cover_sd_mult', 1.0), 'over_sd': tsd * self.cal.get('over_sd_mult', 1.0),'margin': float(m), 'total': float(t), 'market_adj': round(float(self.cal.get('m_c', 0.0) * adj), 2),
                'home_pts': float((t + m) / 2), 'away_pts': float((t - m) / 2),
                'pace': float(pace), 'margin_sd': msd, 'total_sd': tsd, 'min_games': int(gp),
                'home_rated': h != R.NOND1, 'away_rated': a != R.NOND1}

    def rankings(self):
        t = self.ratings.table()
        t = t[t.index.isin(self.cur_ids or self.d1_ids)].copy()   # teams playing this season
        t['adj_o'] = self.ratings.mu + t['O']
        t['adj_d'] = self.ratings.mu + t['D']
        t['adj_t'] = self.ratings.mu_t + t['T']
        t = t.sort_values('net', ascending=False)
        t['rank'] = np.arange(1, len(t) + 1)
        return t
