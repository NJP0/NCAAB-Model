"""Roster-aware preseason prior.

Last season's rating says little about a team that lost its starters or rebuilt through the
transfer portal. Once a team has played, we know who is on its roster, and for each player
what share of his former team's minutes he played last season and how good that team was.
A team's prior offense (and defense) is then a regression on

    ret_s, tr_s   minutes shares of returning players and of Division I transfers (the rest are
                  freshmen and non-D1 arrivals)
    ret_x, tr_x   the same shares times each player's team rating last season
    ret_p, tr_p   their shares of their former team's points (a star vs a role player)
    last_x        the team's own rating last season (program strength: coaching, recruiting)

fit on earlier seasons. Teams that haven't played yet keep the plain regressed prior.
"""
import numpy as np
import pandas as pd

from . import ratings as R

FEATS = ['ret_s', 'tr_s', 'ret_x', 'tr_x', 'last_x', 'ret_p', 'tr_p']


def player_table(players):
    """(season, team_id, player_id) -> minutes, minutes share of the team, first game date."""
    p = players[players['min'].fillna(0) > 0]
    agg = p.groupby(['season', 'team_id', 'player_id']).agg(min=('min', 'sum'), pts=('pts', 'sum'),
                                                             first=('date', 'min')).reset_index()
    tot = agg.groupby(['season', 'team_id'])['min'].transform('sum')
    agg['share'] = agg['min'] / tot
    # Share of the team's points: separates a star from a role player with the same minutes
    agg['pshare'] = agg['pts'] / agg.groupby(['season', 'team_id'])['pts'].transform('sum')
    return agg


class RosterPrior:
    def __init__(self, players, coefs=None):
        self.pt = player_table(players)
        self.coefs = coefs or {}
        self._rows = {}

    def season_rows(self, season, last_table):
        """One row per player seen this season: his team, first game, and last season's share/rating."""
        if season in self._rows:
            return self._rows[season]
        cur = self.pt[self.pt['season'] == season][['team_id', 'player_id', 'first']]
        prev = self.pt[self.pt['season'] == season - 1]
        # A player on two teams last season counts with the one he played more for
        prev = prev.sort_values('min').drop_duplicates('player_id', keep='last')
        prev = prev[['player_id', 'team_id', 'share', 'pshare']].rename(columns={'team_id': 'prev_team'})
        rows = cur.merge(prev, on='player_id', how='left')
        rows['share'] = rows['share'].fillna(0.0)
        rows['pshare'] = rows['pshare'].fillna(0.0)
        rows['ret'] = (rows['prev_team'] == rows['team_id']).astype(float)
        lt = last_table
        d1 = rows['prev_team'].isin(lt.index)
        rows['tr'] = ((rows['ret'] == 0) & d1).astype(float)
        for c in ('O', 'D'):
            rows['p' + c] = rows['prev_team'].map(lt[c]).fillna(0.0)
        self._rows[season] = rows
        return rows

    def features(self, season, day, last_table, side):
        """Per-team features from players who have appeared before `day`."""
        rows = self.season_rows(season, last_table)
        rows = rows[rows['first'] < day]
        if not len(rows):
            return pd.DataFrame(columns=FEATS)
        x = rows['p' + side]
        f = pd.DataFrame({'team': rows['team_id'],
                          'ret_s': rows['share'] * rows['ret'], 'tr_s': rows['share'] * rows['tr'],
                          'ret_x': rows['share'] * rows['ret'] * x, 'tr_x': rows['share'] * rows['tr'] * x,
                          'ret_p': rows['pshare'] * rows['ret'], 'tr_p': rows['pshare'] * rows['tr'],
                          'ret_px': rows['pshare'] * rows['ret'] * x, 'tr_px': rows['pshare'] * rows['tr'] * x})
        f = f.groupby('team').sum()
        f['last_x'] = last_table[side].reindex(f.index).fillna(0.0)
        return f

    def prior(self, season, day, last_table, default):
        """Prior table (O, D, T) for a date: roster-based O and D for teams that have played."""
        if not self.coefs:
            return default
        out = default.copy()
        for side in ('O', 'D'):
            f = self.features(season, day, last_table, side)
            if not len(f):
                continue
            c = self.coefs[side]
            pred = c['b0'] + sum(c[k] * f[k] for k in FEATS)
            f = f[f.index != R.NOND1]
            out = out.reindex(out.index.union(f.index))
            out.loc[f.index, side] = pred.loc[f.index]
        return out.fillna(0.0)


def fit_coefs(rp, finals, seasons, n_games=3, games_by_team=None):
    """Regress each team's final rating on roster features taken after its first `n_games` games.

    finals: {season: final Ratings table (unregressed)}; games_by_team: prepared games, used
    to find the date of each team's n-th game."""
    X = {'O': [], 'D': []}
    for s in seasons:
        if s - 1 not in finals or s not in finals:
            continue
        last, fin = finals[s - 1], finals[s]
        g = games_by_team[games_by_team['season'] == s]
        long = pd.concat([g[['home_team', 'date']].rename(columns={'home_team': 'team'}),
                          g[['away_team', 'date']].rename(columns={'away_team': 'team'})]).sort_values('date')
        nth = long.groupby('team')['date'].apply(lambda d: d.iloc[min(n_games, len(d) - 1)])
        for side in ('O', 'D'):
            rows = []
            for day in sorted(nth.unique()):
                teams = nth.index[nth == day]
                f = rp.features(s, day, last, side)
                rows.append(f.reindex(f.index.intersection(teams)))
            f = pd.concat(rows)
            f = f[f.index != R.NOND1]
            f['y'] = fin[side].reindex(f.index)
            X[side].append(f.dropna())
    coefs = {}
    for side in ('O', 'D'):
        d = pd.concat(X[side]).astype(float)
        A = np.column_stack([np.ones(len(d))] + [d[k].astype(float) for k in FEATS]).astype(float)
        b, *_ = np.linalg.lstsq(A, d['y'].to_numpy(), rcond=None)
        coefs[side] = {'b0': float(b[0]), **{k: float(v) for k, v in zip(FEATS, b[1:])}}
        resid = d['y'].to_numpy() - A @ b
        base = d['y'].to_numpy() - 0.65 * d['last_x'].to_numpy()
        print(f'{side}: n={len(d)} rmse={np.sqrt((resid ** 2).mean()):.2f} '
              f'(regressed last season only: {np.sqrt(((base - base.mean()) ** 2).mean()):.2f})', coefs[side])
    return coefs
