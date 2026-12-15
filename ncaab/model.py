"""Turns a projected margin and total into probabilities for the moneyline, spread and total,
plus the odds helpers shared by the pipeline and the backtest."""
import numpy as np
from scipy.stats import norm


def _ge(mean, sd, k):
    """P(X >= k) for an integer-valued score difference or total centered on `mean`."""
    return 1 - norm.cdf((k - 0.5 - mean) / sd)


def win_prob(margin, sd):
    """Home win chance. A tie after regulation goes to overtime, a coin flip."""
    return float(norm.cdf(margin / sd))


def cover_prob(margin, sd, home_spread):
    """(home covers, push, away covers) for the home team's spread (e.g. -6.5)."""
    need = -home_spread                    # home must win by more than this
    if float(need).is_integer():
        win = _ge(margin, sd, need + 1)
        push = _ge(margin, sd, need) - win
    else:
        win = _ge(margin, sd, np.ceil(need))
        push = 0.0
    return float(win), float(push), float(1 - win - push)


def over_prob(total, sd, line):
    """(over, push, under) for a total points line."""
    if float(line).is_integer():
        over = _ge(total, sd, line + 1)
        push = _ge(total, sd, line) - over
    else:
        over = _ge(total, sd, np.ceil(line))
        push = 0.0
    return float(over), float(push), float(1 - over - push)


def win_prob_given_push(p_win, p_push):
    """Chance a bet wins counting only graded bets (a push returns the stake)."""
    return p_win / (1 - p_push) if p_push < 1 else 0.0


# ---------------------------------------------------------------- odds helpers
def to_american(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)


def implied_prob(odds):
    odds = float(odds)
    return -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)


def payout(odds):
    odds = float(odds)
    return 100 / -odds if odds < 0 else odds / 100


def ev_per_dollar(p_win, odds, p_push=0.0):
    """Expected profit per $1 staked; a push returns the stake."""
    return p_win * payout(odds) - (1 - p_win - p_push)


def no_vig(odds_a, odds_b):
    """Market's fair probability for side A once the bookmaker's margin is removed."""
    a, b = implied_prob(odds_a), implied_prob(odds_b)
    return a / (a + b)
