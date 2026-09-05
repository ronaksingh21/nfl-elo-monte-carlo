"""Build a `games` table of true final scores, straight from the raw nflfastR files.

The `plays` table cannot reconstruct a final score: `score_differential` is measured
pre-snap (so the last play's own points are missing), `qtr` is dropped during
preprocessing (so there is no ordering key), and non-run/pass/punt plays are filtered
out (so the true last play is usually absent). Deriving a margin that way produces an
8% "tie" rate against a real NFL rate near 0.2%.

The raw files already carry game-level `home_score` / `away_score` / `result`, repeated
identically on every row of a game. One drop_duplicates per file is all that is needed.
"""

import argparse
import glob
import os
import sys

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Reuse preprocess_data.standardize_team verbatim so team codes on both sides of the
# join get identical treatment (notably: "LA" is left alone, matching `plays`).
sys.path.insert(0, os.path.join(REPO_ROOT, "nfl-elo-monte-carlo", "src"))
from preprocess_data import standardize_team  # noqa: E402

RAW_DIRS = [
    r"C:\Users\jatin\Downloads\drive-download-20260316T023549Z-1-001",
    r"C:\Users\jatin\Downloads\play_by_plays-20260316T023224Z-1-002\play_by_plays",
]

GAME_COLUMNS = [
    "game_id", "season", "week", "season_type", "game_date",
    "home_team", "away_team", "home_score", "away_score", "result",
]

DDL = """
CREATE TABLE IF NOT EXISTS games (
    game_id     varchar PRIMARY KEY,
    season      integer NOT NULL,
    week        integer NOT NULL,
    season_type varchar,
    game_date   date,
    home_team   varchar NOT NULL,
    away_team   varchar NOT NULL,
    home_score  integer NOT NULL,
    away_score  integer NOT NULL,
    result      integer NOT NULL,
    home_win    integer          -- 1 home, 0 away, NULL on a genuine tie
)
"""


def read_games(folders):
    frames = []
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            df = pd.read_csv(path, usecols=GAME_COLUMNS, low_memory=False)
            games = df.drop_duplicates("game_id")
            print(f"  {os.path.basename(path)}: {len(df)} plays -> {len(games)} games")
            frames.append(games)
    if not frames:
        raise SystemExit("No raw CSVs found. Pass --folder explicitly.")

    games = pd.concat(frames, ignore_index=True)
    before = len(games)
    games = games.drop_duplicates("game_id").reset_index(drop=True)
    if before != len(games):
        print(f"  Dropped {before - len(games)} games duplicated across folders")

    for col in ("home_team", "away_team"):
        games[col] = standardize_team(games[col])

    games["game_date"] = pd.to_datetime(games["game_date"]).dt.date
    for col in ("season", "week", "home_score", "away_score", "result"):
        games[col] = games[col].astype(int)

    # A tie is a real outcome, not a home loss — leave it NULL rather than inventing a winner.
    games["home_win"] = (games["result"] > 0).astype(int)
    games.loc[games["result"] == 0, "home_win"] = None

    return games.sort_values(["season", "week", "game_id"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", action="append", help="Raw PBP folder (repeatable)")
    args = parser.parse_args()

    folders = args.folder or RAW_DIRS
    print("Reading raw play-by-play for game-level scores...")
    games = read_games(folders)
    print(f"Total games: {len(games)}")

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )
    cur = conn.cursor()
    cur.execute(DDL)
    cur.execute("TRUNCATE games")  # rerunnable: replace rather than append

    cols = GAME_COLUMNS + ["home_win"]
    rows = [
        tuple(None if pd.isna(v) else v for v in rec)
        for rec in games[cols].itertuples(index=False, name=None)
    ]
    execute_values(cur, f"INSERT INTO games ({','.join(cols)}) VALUES %s", rows, page_size=1000)
    conn.commit()

    cur.execute("SELECT count(*), count(*) FILTER (WHERE home_win IS NULL) FROM games")
    total, ties = cur.fetchone()
    print(f"Loaded {total} games ({ties} ties)")
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
