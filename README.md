# NCAAB Model

Predicts men's Division I college basketball scores, margins and totals, prices them against
DraftKings' moneyline, spread and total, and publishes the results to a web page several times a
day. Nothing has to be downloaded or typed in by hand.

## What runs each day

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs ten times a day, from early
morning to the late West Coast tip-offs. Each run:

1. **Adds recent games:** re-downloads the last three days of finished games from ESPN (box
   scores, player minutes and DraftKings' closing line) into `data/`.
2. **Fills in results** for logged games: final score and closing line for all three markets.
3. **Re-fits the ratings** as of today (see below). This takes a few seconds.
4. **Predicts today's games** between two Division I teams and prices every bet on the board
   with DraftKings' current line from ESPN.
5. **Saves everything:** appends to `prediction_log.csv` and writes `docs/data/today.json`,
   `docs/data/history.json` and `docs/data/rankings.json`, which the web page reads.

A game's row in the log keeps updating until tip-off, then stays fixed, so the log holds the
last prediction and line before each game.

If newer commits on `main` conflict with a run's output, the run fails with a red X and a
"Predictions not saved" error, and nothing is pushed. Re-run the workflow to predict again.

## The web page

`docs/index.html` is served by GitHub Pages:

- **Today:** tabs for **All games** and **Top 25** (games with at least one AP-ranked team), then one card per game with each team's projected points, win probabilities, fair odds
  and the model's own spread and total next to the book's. Every bet (both moneylines, both
  spreads, over and under) shows its model probability, break-even probability, edge and EV
  per $1. Bets at or above your edge threshold are highlighted. Filter by games with odds,
  value bets only, live games or **conference**, and sort by tip-off, biggest edge or best matchup.
  **Live scores:** the page polls ESPN every 20 seconds while games are on. Each card's big
  numbers become the live (then final) score with the projection underneath, plus the clock, a
  LIVE tag and a live win chance. Games in progress sort to the top, and **Show: Live now**
  lists only those. Each card shows the **model's ML pick** (the side it favors, at the posted
  price) and whether that team is up or down; a bar above the cards keeps today's running
  units from 1 unit on every ML pick, settling as games go final.
- **Results:** straight-up, against-the-spread and over/under records; **units up or down from
  taking the model's ML pick in every game** (1 unit each: total, last 7 days, and split into
  favorites and underdogs); profit from value bets in each market; a cumulative profit chart
  with all four lines; a **Top 25 games** table (ranked vs. ranked, ranked vs. unranked and any
  ranked team) with the straight-up record, units from the model's ML pick and its record and
  units against the spread; and recent games, with AP ranks. Each logged game stores both teams'
  AP rank at tip-off (`home_ap`, `away_ap`). **Against the closing line**
  compares the model's log loss with DraftKings' no-vig closing line in each market, and how
  many points the line moved in our favor after a value bet.
- **Rankings:** every Division I team's adjusted offense, defense, net rating and tempo, with
  **a tab for each conference** (ordered strongest first) showing conference and overall
  records, the team's national rank and its rank within the conference.

## Data: all from ESPN

`ncaab/espn.py` uses ESPN's free public API. For every game since 2009-10 it stores (in
`data/games/{season}.csv` and `data/players/{season}.csv.gz`):

- teams, date, venue, neutral-site and conference-game flags, final score and overtimes
- each team's box score (field goals, threes, free throws, rebounds, turnovers, ...)
- every player's minutes and box score
- the closing line: DraftKings when ESPN has it (recent seasons), otherwise ESPN's consensus
  line (back to about 2015)

Conference names and records come from ESPN's standings.

## Model

Everything is fit from scratch on ESPN data; there are no outside ratings.

**1. Team ratings (`ncaab/ratings.py`).** For each date, every Division I team gets an adjusted
offense, defense and tempo from all of this season's earlier games. Each team's points per 100
possessions in each game are modeled as

    league average + offense[team] + defense[opponent] + home court (0 on neutral floors)

and each game's pace as league pace + tempo[home] + tempo[away]. This is fit by weighted ridge
regression, which pulls every rating toward a preseason prior worth 5 games. Possessions come
from the box score (FGA − OREB + TO + 0.475 × FTA), and overtime is scaled out of pace. All
non-Division I opponents share one rating.

**2. Roster-aware preseason prior (`ncaab/roster.py`).** Last season's rating alone misses
roster turnover. Once a team has played, the model knows who is on the roster, and for each
player his share of his former team's minutes and points last season and that team's rating. A
team's prior is a regression on returning players' and Division I transfers' minutes and
points shares, weighted by their former teams' ratings, plus the program's own rating last
season. Freshmen and non-D1 arrivals fill the remaining minutes.

**3. Market adjustment from past closing lines.** Before each date, the model compares its own
pre-game projections for each team's *earlier* games with those games' closing spreads and
totals, and fits a per-team adjustment (ridge worth 3 games, 30-day half-life). This picks up
what box scores miss, such as injuries and roster news. Only lines from games already played
are used, never the line of the game being predicted.

**4. Calibration and probabilities (`ncaab/engine.py`, `ncaab/model.py`).** A linear correction,
fit in the backtest, turns the ratings projection and the market adjustment into a margin and
a total. Results scatter around them on a normal curve whose width shrinks as teams play
more games (about 13 points of margin in November, 11 by March). Win chances come from that
curve. Against the book's spread and total the model uses a wider curve (2.4× for spreads,
4.8× for totals), fit by maximum likelihood on past covers and overs. The line already knows
most of what the model knows, so a gap between the two is worth much less than the raw error
suggests. Without this, the model's spread and total probabilities scored worse than a coin
flip against the closing line. Whole-number lines are priced with pushes.

Settings were chosen by walk-forward parameter search (`ncaab/tune.py`). These didn't help and
were left out: recency weighting within a season, capping blowouts, counting games without a
box score using an estimated pace, and letting the market adjustment's weight vary with games
played.

### Backtest (`python -m ncaab.evaluate`)

Walk-forward and out of sample: every game is predicted from data before its date. The
roster-prior and calibration coefficients are fit on 2011-2018 only, and the scores below
cover 2019 through this season (45,159 games, 32,605 with a closing spread). ESPN has no lines
for 2024 and 2025, so market comparisons skip those seasons. Older lines are ESPN's consensus;
recent ones are DraftKings.

| | Model | Closing line |
|---|---|---|
| Margin RMSE (games with a spread) | 11.39 pts | 11.34 pts |
| Total RMSE (games with a total) | 16.85 pts | 16.65 pts |
| Moneyline log loss | 0.5336 | 0.5347 |
| Spread cover log loss (coin flip = 0.6931) | 0.6920 | |
| Straight-up winner | 72.4% | |

The model is close to the closing line, the sharpest number available, but not better on
spreads or totals. On moneylines it is slightly better overall, though worse in the last two
seasons. Its spread probabilities carry a small edge over a coin flip at the closing number;
its total probabilities carry none (the fitted curve is so wide that total edges are rare).
This season so far (backfilled, 1,859 games) the margin error is 12.1 points against the
market's 11.7. Early-season games are the hardest, and the market knows more about rosters
than box scores do.

Spread bets with an edge, flat 1 unit at the closing line (−110 where ESPN has no price):

| Edge ≥ | 2019-2023 (consensus lines) | 2026-2027 (DraftKings closing lines) |
|---|---|---|
| 3% | 4,305 bets, 54.9% won, +5% ROI | 1,633 bets, 53.2%, +1.5% |
| 5% | 2,249 bets, 58.2%, +11% | 977 bets, 53.0%, +1.2% |

The edge against the older consensus lines mostly disappears against DraftKings' real
closing lines, where it is about break-even after the vig. Moneyline value bets lost money at
every threshold. Treat the edges on the page as the model's opinion, not as proven profit.
(This season's backfilled rows use calibration fit on all seasons, this one included.)

## Run it yourself

```bash
pip install -r requirements.txt
python -m ncaab.pipeline               # today's games (US Eastern date)
python -m ncaab.pipeline 2026-12-15    # a specific date
python -m ncaab.backtest calibrate     # walk-forward backtest; refits models/calibration.json
python -m ncaab.backfill 2026-11-03 2026-12-14   # fill days the daily run missed
python -m ncaab.store backfill 2010 2027         # re-download every season (~1.5 hours)
cd docs && python -m http.server       # view the page at http://localhost:8000
```

## Files

| Path | What it is |
|---|---|
| `ncaab/espn.py` | ESPN API: scoreboards, box scores, odds, conferences |
| `ncaab/store.py` | Downloads games into `data/games` and `data/players` |
| `ncaab/ratings.py` | Opponent-adjusted efficiency and tempo ratings |
| `ncaab/roster.py` | Roster-aware preseason prior (returning players, transfers) |
| `ncaab/engine.py` | Ratings as of a date + calibration -> projected margin, total and their spread |
| `ncaab/model.py` | Win, cover and over/under probabilities; odds math |
| `ncaab/pipeline.py` | The daily run |
| `ncaab/backtest.py` | Walk-forward backtest and calibration fit |
| `ncaab/tune.py` | Parameter search |
| `ncaab/backfill.py` | Fills missed days in the log from pre-game data only |
| `models/` | Calibration and roster-prior coefficients fit by the backtest |
| `docs/` | The web page and the JSON it reads |
| `prediction_log.csv` | Every logged prediction and result |
