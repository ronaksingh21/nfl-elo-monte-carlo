# NFL Elo Ratings + Monte Carlo Outcome Prediction
The code, after removing all non public files and data, was taken from my school github profile to display my work, which is why there are limited commits.
Predicting NFL game outcomes from 25 seasons of play-by-play data using an Elo
rating system and Monte Carlo simulation, plus an exploratory analysis of
play-calling tendencies.

**Headline result: 62.8% accuracy (179/285) predicting 2024 regular-season game
winners**, trained on prior seasons and tested out-of-sample on 2024.

---

## Dataset

| | |
|---|---|
| Plays | 901,698 |
| Games | 6,730 |
| Seasons | 2000–2024 (25 seasons) |
| Source | [nflverse / nfl_data_py](https://github.com/nflverse/nfl_data_py) play-by-play |

Raw play-by-play is pulled from the public nflverse dataset and reduced to a
per-season set of analysis-ready columns (down, distance, field position, score
differential, play type, yards gained, etc.).

A 500-row sample lives in `data/sample/` so the repo stays lightweight — the
full preprocessed set (~100 MB) is regenerated with `src/preprocess_data.py`.

---

## How the model works

1. **Aggregate** each game into one row: home/away team, final margin, and
   per-team efficiency stats (yards per play, turnover rate, TD rate).
2. **Train Elo** by replaying every training game chronologically. All teams
   start at 1500; ratings update after each game with K-factor 24.
3. **Simulate** each 2024 game 1,000 times. The Elo win probability (including a
   +65-point home-field advantage) drives Bernoulli draws; the fraction of
   simulated home wins becomes the predicted probability, and ≥0.5 is a
   predicted home win.
4. **Evaluate** predictions against actual 2024 results.

### Parameters

| Parameter | Value | Notes |
|---|---|---|
| `BASE_ELO` | 1500 | Starting rating |
| `HOME_FIELD_ADVANTAGE` | 65 | ≈ historical 54% home win rate |
| `K_FACTOR` | 24 | Standard NFL Elo analyses use 20–32 |
| `SIMULATIONS` | 1000 | Draws per game |

---

## Results

| Metric | Value |
|---|---|
| Test set | 2024 regular season, 285 games |
| Correct predictions | 179 |
| Accuracy | 62.8% |

Calibration and confusion-matrix figures are in `figures/`.

### On the expected-value betting module

`src/expected_value.py` implements EV mechanics over the model's win
probabilities and reports a 13.68% return on flat $100 stakes.

**This number should not be read as a betting result.** No real sportsbook odds
were available, so the "market" is synthesized from the model's own
probabilities plus Gaussian noise and a vig adjustment — the model is scored
against a noisy copy of itself rather than a real market. The framework flags a
positive-EV bet on 78% of games; genuine market edges appear in a far smaller
fraction. The module demonstrates the EV/Kelly-adjacent math, not a profitable
strategy. Joining real historical odds is the obvious next step.

---

## Play-calling analysis

`src/create_plots.py` produces a 10-figure suite examining how situation drives
pass-vs-run tendency: pass rate by down and distance, by score bucket, by game
script, and fourth-down go-for-it decisions.

This is **descriptive analysis, not a trained classifier** — the figures
characterize league-wide tendencies rather than predicting individual play
calls.

---

## Repository layout

```
src/
  get_nfl_data.py      Pull raw play-by-play from nflverse
  preprocess_data.py   Reduce/clean raw data into per-season CSVs
  elo_monte_carlo.py   Train Elo, run Monte Carlo, evaluate 2024
  expected_value.py    EV framework over model probabilities
  create_plots.py      Figure generation
tests/                 Unit tests for Elo and EV logic
data/                  Model outputs + a small sample of preprocessed data
figures/               Generated plots
```

---

## Running it

```bash
pip install -r requirements.txt

python src/preprocess_data.py       # regenerate preprocessed seasons
python src/elo_monte_carlo.py       # train Elo + simulate 2024
python src/expected_value.py        # EV analysis over the results
python src/create_plots.py          # generate figures

pytest -q                           # run tests
```

Requires Python 3.9+.

---

## Limitations

- Elo uses only game results and home field; it ignores injuries, rest,
  weather, and personnel changes.
- The EV module uses synthetic odds (see above) and is not a market backtest.
- Play-calling work is exploratory, not predictive.
- 2024 is a single test season — 285 games is a small sample, and the accuracy
  figure carries meaningful variance.

## Authors

Ronak Singh and Advaith Voodem.

## Acknowledgements

Play-by-play data from [nflverse](https://github.com/nflverse/nfl_data_py) (MIT).
