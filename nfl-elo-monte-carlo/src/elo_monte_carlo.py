"""
OVERVIEW

Trains an Elo rating system on historical NFL play-by-play data from
2019–2023, then simulates the 2024 season game-by-game to generate home-win
probabilities and binary win/loss predictions. Each game is simulated 1,000
times to convert the Elo probability into a stable predicted win rate.
 
Reported accuracy on 2024 test games: 62.807%
 
The script is for Challenge Goal 1 (Monte Carlo Outcome Simulation) 
and Challenge Goal 2 (Expected-Value Betting Framework) described
in the final report. Challenge Goal 2 is partially implemented: the script
outputs calibrated home-win probabilities that can be compared against
sportsbook implied probabilities to compute expected value, but a joined
sportsbook-odds dataset was not available for a full backtest.
 
HOW THE MODEL WORKS

1. Load training data (all seasons except 2024).
2. Summarize each game into one row: home/away team, home margin, and
   per-team efficiency stats (yards per play, turnover rate, TD rate, etc.).
3. Train Elo ratings by replaying every training game in chronological order.
   After each game, both teams' ratings update using the standard Elo formula
   with K-factor = 24. Ratings start at 1500 for all teams.
4. For each 2024 game, compute the Elo-based home-win probability (including
   a +65-point home-field advantage), then draw 1,000 Bernoulli samples.
   The fraction of simulations won by the home team is the reported
   "simulated probability"; the binary prediction is 1 if that fraction >= 0.5.
5. Save results to final_report/2024_monte_carlo_results.csv.
 
KEY PARAMETERS (edit at the top of this file)

  BASE_ELO              = 1500   Starting rating for all teams.
  HOME_FIELD_ADVANTAGE  = 65     Elo points added to the home team's rating
                                 before computing win probability. Roughly
                                 calibrated to the historical ~54% NFL home
                                 win rate.
  K_FACTOR              = 24     Controls how quickly ratings update after
                                 each game. Higher values = faster adjustment,
                                 more volatility. Standard NFL Elo analyses
                                 use 20–32.
  SIMULATIONS           = 1000   Number of random draws per game. Increasing
                                 this makes the simulated probability smoother
                                 but does not change the binary prediction.
 
INPUT FILES

Preprocessed play-by-play CSVs in:
 
  data_organized/reduced_data/preprocessed_YYYY.csv
 
The script automatically discovers all matching files and splits them into
training (all years except 2024) and test (2024 only). Adding more historical
years (e.g. 2015–2018) will improve Elo convergence.
 
Expected columns used by this script:
 
  game_id            — unique game identifier string
  season             — integer season year
  week               — integer week number (used for chronological ordering)
  posteam            — abbreviation of the team on offense
  home_team          — abbreviation of the home team
  away_team          — abbreviation of the away team
  score_differential — offense score minus defense score at snap (float)
  play_type          — "pass", "run", or "punt" (used for efficiency stats)
  yards_gained       — net yards on the play (float)
  touchdown          — 1 if the play scored a touchdown, else 0
  turnover           — 1 if the play ended in a turnover, else 0
 
OUTPUT FILES

  final_report/2024_monte_carlo_results.csv
 
  One row per 2024 game with these columns:
    game_id                      — game identifier
    season, week                 — scheduling info
    home_team, away_team         — team abbreviations
    actual_home_win              — 1 if the home team won, 0 if not
    predicted_home_win           — 1 if the model predicted a home win
    home_win_probability         — Elo-derived analytic probability (pre-simulation)
    home_win_simulated_probability — fraction of 1,000 simulations won by home team
    home_margin                  — actual final score differential (home − away)
 
SETUP

Requires Python 3.9+ and the following packages:
 
  pip install numpy pandas
 
USAGE

1. Confirm your preprocessed CSVs are in data_organized/reduced_data/.
   At minimum, you need at least one training year and preprocessed_2024.csv.
 
2. Confirm the output directory exists (or create it):
 
       mkdir -p final_report
 
3. Run from the project root:
 
       python mach_learning.py
 
4. The script prints a summary table and accuracy figure to the console,
   then saves the full results CSV to final_report/2024_monte_carlo_results.csv.
 
"""

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

DATA_FOLDER = Path(__file__).resolve().parents[1] / "processed_data"
BASE_ELO = 1500
HOME_FIELD_ADVANTAGE = 65
K_FACTOR = 24
SIMULATIONS = 1000


def extract_year(path):
    match = re.search(r"(19\d{2}|20\d{2})", str(path))
    return int(match.group(1)) if match else None


def load_play_data(exclude_years=None, only_years=None):
    exclude_years = set(exclude_years or [])
    only_years = set(only_years) if only_years is not None else None
    files = sorted(glob.glob(str(DATA_FOLDER / "preprocessed_*.csv")))
    rows = []

    for path in files:
        year = extract_year(path)
        if only_years is not None and year not in only_years:
            continue
        if year in exclude_years:
            continue
        df = pd.read_csv(path, low_memory=False)
        df["_source_year"] = year
        rows.append(df)

    if not rows:
        raise ValueError("No input files found for the requested years.")
    df = pd.concat(rows, ignore_index=True)
    df = df.dropna(subset=["game_id", "home_team", "away_team", "posteam", "score_differential"])
    return df


def load_true_results():
    """Final scores from the `games` table, built by build_games.py from the raw files.

    The old approach read the last retained play's `score_differential`. That value is
    measured pre-snap, so it misses any points scored on the final play, and the true
    last play is usually filtered out during preprocessing. It got the winner wrong in
    7% of games. These are the actual scores instead.
    """
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )
    try:
        truth = pd.read_sql(
            "SELECT game_id, result AS home_margin, home_win FROM games", conn
        )
    finally:
        conn.close()
    return truth.set_index("game_id")


def summarize_games(df, truth):
    games = []

    grouped = df.groupby("game_id", sort=False)
    for game_id, group in grouped:
        home_team = group["home_team"].iloc[0]
        away_team = group["away_team"].iloc[0]
        season = int(group["season"].iloc[0]) if "season" in group.columns else extract_year(game_id)
        week = int(group["week"].iloc[0]) if "week" in group.columns else None

        if game_id not in truth.index:
            continue
        home_margin = float(truth.at[game_id, "home_margin"])
        home_win = truth.at[game_id, "home_win"]

        home_plays = group[group["posteam"] == home_team]
        away_plays = group[group["posteam"] == away_team]

        def team_summary(plays):
            plays = plays.copy()
            yards = plays["yards_gained"].fillna(0).astype(float)
            total = len(plays)
            run_count = int((plays["play_type"] == "run").sum()) if "play_type" in plays.columns else 0
            pass_count = int((plays["play_type"] == "pass").sum()) if "play_type" in plays.columns else 0
            touchdown_count = int(plays["touchdown"].fillna(0).astype(int).sum()) if "touchdown" in plays.columns else 0
            turnover_count = int(plays["turnover"].fillna(0).astype(int).sum()) if "turnover" in plays.columns else 0
            return {
                "total_plays": total,
                "total_yards": float(yards.sum()),
                "yards_per_play": float(yards.mean()) if total else 0.0,
                "run_pct": float(run_count / total) if total else 0.0,
                "pass_pct": float(pass_count / total) if total else 0.0,
                "touchdown_rate": float(touchdown_count / total) if total else 0.0,
                "turnover_rate": float(turnover_count / total) if total else 0.0,
            }

        home_stats = team_summary(home_plays)
        away_stats = team_summary(away_plays)

        games.append(
            {
                "game_id": game_id,
                "season": season,
                "week": week,
                "home_team": home_team,
                "away_team": away_team,
                "home_margin": home_margin,
                # NULL on a genuine tie; Elo scores those as a half-win.
                "home_win": float(home_win) if pd.notna(home_win) else 0.5,
                **{f"home_{k}": v for k, v in home_stats.items()},
                **{f"away_{k}": v for k, v in away_stats.items()},
            }
        )

    return pd.DataFrame(games)


def elo_probability(home_rating, away_rating, home_field=HOME_FIELD_ADVANTAGE):
    diff = (home_rating + home_field) - away_rating
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def train_elo_ratings(game_summary):
    ratings = {}
    sorted_games = game_summary.sort_values(["season", "week", "game_id"], na_position="last")

    for _, row in sorted_games.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_rating = ratings.get(home, BASE_ELO)
        away_rating = ratings.get(away, BASE_ELO)
        expected = elo_probability(home_rating, away_rating)
        actual = float(row["home_win"])

        ratings[home] = home_rating + K_FACTOR * (actual - expected)
        ratings[away] = away_rating + K_FACTOR * ((1.0 - actual) - (1.0 - expected))

    return ratings


def simulate_outcomes(test_games, ratings, simulations=SIMULATIONS):
    rows = []
    rng = np.random.default_rng(42)

    for _, row in test_games.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_rating = ratings.get(home, BASE_ELO)
        away_rating = ratings.get(away, BASE_ELO)
        p_home = elo_probability(home_rating, away_rating)
        draws = rng.random(simulations)
        home_wins = int((draws < p_home).sum())
        game_prob = home_wins / simulations
        predicted_home_win = int(game_prob >= 0.5)

        rows.append(
            {
                "game_id": row["game_id"],
                "season": row["season"],
                "week": row["week"],
                "home_team": home,
                "away_team": away,
                "actual_home_win": row["home_win"],
                "predicted_home_win": predicted_home_win,
                "home_win_probability": p_home,
                "home_win_simulated_probability": game_prob,
                "home_margin": row["home_margin"],
            }
        )

    return pd.DataFrame(rows)


def print_summary(results):
    # A tie has no winner to predict, so it is excluded from the accuracy denominator.
    decided = results[results["actual_home_win"] != 0.5]
    ties = len(results) - len(decided)
    total = len(decided)
    correct = int((decided["actual_home_win"] == decided["predicted_home_win"]).sum())
    accuracy = correct / total if total else 0.0

    print("\n2024 Monte Carlo simulation results")
    print(f"Training years: all processed_data CSVs except 2024")
    print(f"Test games: {total} (excluding {ties} tie(s))")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.3%}\n")

    print(results.sort_values("home_win_probability", ascending=False).head(10).to_string(index=False,
        columns=["game_id", "home_team", "away_team", "home_win_probability", "home_win_simulated_probability", "actual_home_win", "predicted_home_win"]))


def main():
    print("Loading training data...")
    train_df = load_play_data(exclude_years={2024})
    print(f"  Training plays: {len(train_df)}")

    print("Loading test data for 2024...")
    test_df = load_play_data(only_years={2024})
    print(f"  Test plays: {len(test_df)}")

    print("Loading true final scores from the games table...")
    truth = load_true_results()
    print(f"  Ground-truth games: {len(truth)}")

    print("Summarizing training games...")
    train_games = summarize_games(train_df, truth)
    print(f"  Training games: {len(train_games)}")

    print("Summarizing 2024 games...")
    test_games = summarize_games(test_df, truth)
    print(f"  Test games: {len(test_games)}")

    print("Training Elo ratings...")
    ratings = train_elo_ratings(train_games)
    print(f"  Trained ratings for {len(ratings)} teams")

    print(f"Simulating {SIMULATIONS} runs per game...")
    results = simulate_outcomes(test_games, ratings, simulations=SIMULATIONS)
    print_summary(results)

    output_path = Path.cwd() / "final_report" / "2024_monte_carlo_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved detailed results to {output_path}")


if __name__ == "__main__":
    main()

