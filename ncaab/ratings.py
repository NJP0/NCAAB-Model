"""Opponent-adjusted team ratings, KenPom-style, solved fresh for any date.

For every game before the date, each team's offense gets one observation:

    points per 100 possessions = mu + O[offense] + D[defense] + hca * location

and each game one pace observation (possessions per 40 minutes) = mu_t + T[home] + T[away].
`location` is +1 at home, -1 away, 0 on a neutral floor. Observations are weighted by recency,
and every rating is pulled toward a preseason prior (last season's final rating, regressed toward
average) with the strength of `prior_games` games, so early-season ratings lean on the prior and
fade into the current season's results as games pile up.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

NOND1 = 'NOND1'   # every non-Division I opponent shares one rating


@dataclass
class Config:
    half_life: float = 60.0        # days; weight of a game halves every this many days
    prior_games: float = 6.0       # strength of the preseason prior, in games
    prior_games_tempo: float = 4.0
    regress: float = 0.65          # share of last season's rating carried into the preseason prior
    regress_tempo: float = 0.75
    margin_cap: float = 30.0       # points per 100 possessions: blowouts count no more than this
    mkt_lam: float = 3.0           # market adjustment from past closing lines: ridge strength in games
    mkt_half_life: float = 30.0    # and recency half-life in days (0 lam = off)
    extra: dict = field(default_factory=dict)


def prepare(games):
    """Game rows -> analysis table with possessions, efficiencies and pace, and team ids mapped."""
    g = games.copy()
    g = g[g['home_score'].notna() & g['away_score'].notna()]
    # A zero (or near-zero) score is a forfeit or a data error, not a basketball result
    g = g[(g['home_score'] >= 20) & (g['away_score'] >= 20)]
    for s in ('home', 'away'):
        g[f'{s}_poss'] = g[f'{s}_fga'] - g[f'{s}_oreb'] + g[f'{s}_tov'] + 0.475 * g[f'{s}_fta']
    g['poss'] = (g['home_poss'] + g['away_poss']) / 2
    g['periods'] = g['periods'].fillna(2).clip(lower=2)
    g['minutes'] = 40 + 5 * (g['periods'] - 2)
    g['pace'] = g['poss'] * 40 / g['minutes']
    ok = g['poss'].between(40, 130)
    g = g[ok | g['poss'].isna()].copy()
    # Games without a box score are left out of the ratings (they're still predicted). Counting
    # them with an estimated pace made the backtest worse: ESPN's boxless games are often bad records.
    g['has_box'] = g['poss'].notna()
    g['has_pace'] = g['has_box']
    # Some older ESPN lines are first-half or garbled numbers (2013-15 totals average 90): drop them
    g.loc[~g['line_total'].between(100, 200), 'line_total'] = np.nan
    g.loc[g['line_home_spread'].abs() > 50, 'line_home_spread'] = np.nan
    g['home_eff'] = 100 * g['home_score'] / g['poss']
    g['away_eff'] = 100 * g['away_score'] / g['poss']
    g['loc'] = np.where(g['neutral'] == 1, 0, 1)
    g['margin'] = g['home_score'] - g['away_score']
    g['total'] = g['home_score'] + g['away_score']
    g['date'] = g['date'].astype(str)
    g['ord'] = pd.to_datetime(g['date']).map(pd.Timestamp.toordinal)

    # Division I teams carry an ESPN conference id; non-D1 opponents (almost) never do. Deciding by
    # that rather than by games played keeps membership the same on every date of a season, so the
    # live run and the backtest agree.
    long = pd.concat([g[['season', 'home_id', 'home_conf']].set_axis(['season', 'id', 'conf'], axis=1),
                      g[['season', 'away_id', 'away_conf']].set_axis(['season', 'id', 'conf'], axis=1)],
                     ignore_index=True)
    has = long['conf'].notna().groupby([long['season'], long['id']]).mean()
    d1 = set(has[has >= 0.5].index)
    for s in ('home', 'away'):
        keys = list(zip(g['season'], g[f'{s}_id']))
        g[f'{s}_team'] = [t if (se, t) in d1 else NOND1 for se, t in keys]
    return g.sort_values(['date', 'game_id']).reset_index(drop=True)


@dataclass
class Ratings:
    teams: list
    O: np.ndarray
    D: np.ndarray
    T: np.ndarray
    mu: float
    hca: float
    mu_t: float
    games: dict          # team -> games played this season (before the date)

    def idx(self, t):
        return self._ix.get(t, self._ix.get(NOND1))

    def __post_init__(self):
        self._ix = {t: i for i, t in enumerate(self.teams)}

    def table(self):
        return pd.DataFrame({'team': self.teams, 'O': self.O, 'D': self.D, 'T': self.T,
                             'net': self.O - self.D,
                             'games': [self.games.get(t, 0) for t in self.teams]}).set_index('team')

    def predict(self, home, away, loc):
        """(home points, away points, pace) for a game; loc 1 = true home game, 0 = neutral."""
        h, a = self.idx(home), self.idx(away)
        if h is None or a is None:
            return None
        eh = self.mu + self.O[h] + self.D[a] + self.hca * loc
        ea = self.mu + self.O[a] + self.D[h] - self.hca * loc
        pace = self.mu_t + self.T[h] + self.T[a]
        return eh * pace / 100, ea * pace / 100, pace


def fit(g, day_ord, prior, cfg, mu0=None, hca0=None, mu_t0=None):
    """Ratings from the prepared games `g` (already limited to one season, before the date).

    prior: DataFrame indexed by team with columns O, D, T (relative to average).
    """
    teams = sorted(set(g['home_team']) | set(g['away_team']) | set(prior.index) | {NOND1})
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    pO = prior['O'].reindex(teams).fillna(0).to_numpy().copy()
    pD = prior['D'].reindex(teams).fillna(0).to_numpy().copy()
    pT = prior['T'].reindex(teams).fillna(0).to_numpy().copy()
    # A team new to the data (or to D1) starts at the non-D1 pool's prior, which is well below average
    if NOND1 in prior.index:
        new = ~pd.Index(teams).isin(prior.index)
        pO[new] = prior.loc[NOND1, 'O'] * 0.5
        pD[new] = prior.loc[NOND1, 'D'] * 0.5

    games_played = pd.concat([g['home_team'], g['away_team']]).value_counts().to_dict()
    b = g[g['has_box']]
    if len(b) == 0:
        return Ratings(teams, pO, pD, pT, mu0 or 103.0, hca0 or 1.6, mu_t0 or 68.0, games_played)

    w = 0.5 ** ((day_ord - b['ord'].to_numpy()) / cfg.half_life)
    hi = b['home_team'].map(ix).to_numpy()
    ai = b['away_team'].map(ix).to_numpy()
    loc = b['loc'].to_numpy().astype(float)
    m = len(b)

    # ---- efficiency: unknowns [O (n), D (n), mu, hca]
    he, ae = b['home_eff'].to_numpy(), b['away_eff'].to_numpy()
    # Cap blowouts: shrink both sides toward the game mean so the gap is at most margin_cap
    gap = he - ae
    capped = np.clip(gap, -cfg.margin_cap, cfg.margin_cap)
    mid = (he + ae) / 2
    he, ae = mid + capped / 2, mid - capped / 2
    y = np.concatenate([he - pO[hi] - pD[ai], ae - pO[ai] - pD[hi]])
    off = np.concatenate([hi, ai])
    dfn = np.concatenate([ai, hi])
    lcol = np.concatenate([loc, -loc])
    ww = np.concatenate([w, w])
    S = 1000.0   # scaling makes the damping on mu and hca negligible
    r = np.arange(2 * m)
    data = np.concatenate([np.ones(2 * m), np.ones(2 * m), np.full(2 * m, S), lcol * S])
    rows = np.concatenate([r, r, r, r])
    cols = np.concatenate([off, n + dfn, np.full(2 * m, 2 * n), np.full(2 * m, 2 * n + 1)])
    sw = np.sqrt(ww)
    A = csr_matrix((data * np.tile(sw, 4), (rows, cols)), shape=(2 * m, 2 * n + 2))
    # damp^2 = prior strength: prior_games games' worth of weight-1 observations
    sol = lsqr(A, y * sw, damp=np.sqrt(cfg.prior_games), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    O = pO + sol[:n]
    D = pD + sol[n:2 * n]
    mu, hca = sol[2 * n] * S, sol[2 * n + 1] * S
    # Keep ratings relative to average: re-center (D1 teams) into mu
    d1 = np.array([t != NOND1 for t in teams])
    cO, cD = O[d1].mean(), D[d1].mean()
    O, D, mu = O - cO, D - cD, mu + cO + cD

    # ---- pace: unknowns [T (n), mu_t]
    # Games without a box score carry no tempo information
    pace = np.nan_to_num(b['pace'].to_numpy())
    yt = pace - pT[hi] - pT[ai]
    r = np.arange(m)
    sw = sw * np.concatenate([b['has_pace'].to_numpy(), b['has_pace'].to_numpy()])
    A = csr_matrix((np.concatenate([sw[:m], sw[:m], np.full(m, S) * sw[:m]]),
                    (np.concatenate([r, r, r]), np.concatenate([hi, ai, np.full(m, n)]))), shape=(m, n + 1))
    sol = lsqr(A, yt * sw[:m], damp=np.sqrt(cfg.prior_games_tempo), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    T = pT + sol[:n]
    mu_t = sol[n] * S
    cT = T[d1].mean()
    T, mu_t = T - cT, mu_t + 2 * cT
    return Ratings(teams, O, D, T, mu, hca, mu_t, games_played)


def next_prior(r, cfg):
    """End-of-season ratings -> next season's preseason prior."""
    t = r.table()
    return pd.DataFrame({'O': t['O'] * cfg.regress, 'D': t['D'] * cfg.regress, 'T': t['T'] * cfg.regress_tempo})


EMPTY_PRIOR = pd.DataFrame({'O': [0.0], 'D': [0.0], 'T': [0.0]}, index=[NOND1])


def fit_market_adjust(past, day_ord, lam, half_life, kind='margin'):
    """Per-team adjustment learned from past closing lines (kind 'margin': spreads; 'total': totals).

    For each earlier game with a closing spread, the gap between the market's margin
    (-home_spread) and the model's own pre-game margin is fit as adj[home] - adj[away] + c, with
    a ridge pull to zero worth `lam` games and recency weighting. adj then says how much better
    (in points) the market has rated a team than the model, e.g. through injuries or roster news
    that box scores don't show yet. Returns ({team: adj}, {team: lined games})."""
    line, raw, sign = (('line_home_spread', 'raw_margin', -1.0) if kind == 'margin'
                       else ('line_total', 'raw_total', 1.0))
    if raw not in past:
        return {}, {}
    b = past[past[line].notna() & past[raw].notna()]
    if not len(b):
        return {}, {}
    teams = sorted(set(b['home_team']) | set(b['away_team']))
    ix = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(b)
    # margin: market margin - model margin = adj[home] - adj[away] + c
    # total:  market total - model total   = adj[home] + adj[away] + c
    y = (sign * b[line] - b[raw]).to_numpy()
    other = -1.0 if kind == 'margin' else 1.0
    w = np.sqrt(0.5 ** ((day_ord - b['ord'].to_numpy()) / half_life))
    hi, ai = b['home_team'].map(ix).to_numpy(), b['away_team'].map(ix).to_numpy()
    r = np.arange(m)
    S = 1000.0
    A = csr_matrix((np.concatenate([w, other * w, w * S]), (np.concatenate([r, r, r]),
                    np.concatenate([hi, ai, np.full(m, n)]))), shape=(m, n + 1))
    sol = lsqr(A, y * w, damp=np.sqrt(lam), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    adj = {t: float(sol[i]) for t, i in ix.items() if t != NOND1}
    cnt = pd.concat([b['home_team'], b['away_team']]).value_counts().to_dict()
    return adj, cnt
