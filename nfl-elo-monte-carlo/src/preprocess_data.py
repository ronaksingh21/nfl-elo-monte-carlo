'''
This file is intended to do the following types of work:
    * download data from APIs  
    * screenscrape data from websites  
    * reduce the size of large datasets to something more manageable  
    * clean data: reduce/rename columns, normalize strings, adjust values  
    * generate data through relatively complicated calculations   
'''

import re
import os
import argparse
import glob
import numpy as np
import pandas as pd

OUTPUT_DIR = "./processed_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(df, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"  Saved {len(df)} rows x {len(df.columns)} cols -> {path}")


TEAM_MAP = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
    "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Oakland Raiders": "LV",
    "Los Angeles Chargers": "LAC", "San Diego Chargers": "LAC",
    "Los Angeles Rams": "LAR", "St. Louis Rams": "LAR",
    "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO",
    "New York Giants": "NYG", "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS", "Washington Football Team": "WAS",
    "Washington Redskins": "WAS",
    "JAC": "JAX", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE",
    "HST": "HOU", "NWE": "NE", "NOR": "NO", "SFO": "SF",
    "KAN": "KC", "GNB": "GB",
}

KEEP = [
    "game_id", "quarter", "time", "down", "ydstogo",
    "yardline_100", "score_differential",
    "play_type", "pass_length",
    "passer_player_name", "rusher_player_name", "receiver_player_name",
    "yards_gained", "touchdown", "turnover",
    "home_team", "away_team", "posteam", "defteam",
    "season", "week", "game_date",
]


def standardize_team(series):
    """Map full team names and alternate abbreviations to a standard short code."""
    return series.astype(str).str.strip().replace(TEAM_MAP).str.upper()


def process_pbp(df, year=None):
    """Clean a single PBP dataframe — filter plays, cast types, encode targets.
    Gracefully skips any column that doesn't exist in this year's data."""
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    present = [c for c in KEEP if c in df.columns]
    missing = [c for c in KEEP if c not in df.columns]
    if missing:
        print(f"    Note: {len(missing)} expected columns not found and will be skipped: {missing}")
    df = df[present].copy()

    if "play_type" in df.columns:
        df = df[df["play_type"].isin(["run", "pass", "punt", "kickoff", "penalty"])].copy()

    if "season" not in df.columns:
        df["season"] = year if year else None
    if "week" not in df.columns and "game_id" in df.columns:
        extracted = df["game_id"].astype(str).str.extract(r"_(\d{2})_")
        if extracted[0].notna().any():
            df["week"] = extracted[0].astype(float)

    for col in ["home_team", "away_team", "posteam", "defteam"]:
        if col in df.columns:
            df[col] = standardize_team(df[col])

    for col in ["down", "ydstogo", "yardline_100", "yards_gained", "score_differential"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["touchdown", "turnover"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    if "pass_length" in df.columns:
        df["pass_length"] = df["pass_length"].astype(str).str.strip().str.lower()
        df["pass_length_encoded"] = df["pass_length"].map({"short": 0, "deep": 1})

    if "play_type" in df.columns:
        df["play_type_binary"] = df["play_type"].map({"run": 0, "pass": 1})

    if "score_differential" in df.columns:
        df["score_bucket"] = pd.cut(
            df["score_differential"],
            bins=[-100, -14, -7, -3, 0, 3, 7, 14, 100],
            labels=["down_big", "down_2td", "down_1td", "down_fg",
                    "tied", "up_fg", "up_1td", "up_big"]
        )

    critical = [c for c in ["down", "ydstogo", "yardline_100"] if c in df.columns]
    if critical:
        df = df.dropna(subset=critical)

    return df


def extract_year(filename):
    """Pull a 4-digit year from a filename, e.g. pbp_2024.csv -> 2024."""
    match = re.search(r"(20\d{2}|19\d{2})", os.path.basename(filename))
    return match.group(1) if match else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pbp",    help="Single PBP CSV file")
    group.add_argument("--folder", help="Folder containing multiple PBP CSVs")
    args = parser.parse_args()

    if args.pbp:
        year = extract_year(args.pbp)
        out_name = f"preprocessed_{year}" if year else "preprocessed"
        print(f"Loading {args.pbp}...")
        df = pd.read_csv(args.pbp, low_memory=False)
        print(f"  Raw: {df.shape}")
        df = process_pbp(df, year=year)
        print(f"  Clean: {df.shape}")
        save(df, out_name)

    elif args.folder:
        files = sorted(glob.glob(os.path.join(args.folder, "*.csv")))
        if not files:
            print(f"No CSV files found in {args.folder}")
            exit(1)
        print(f"Found {len(files)} CSV files in {args.folder}")
        for f in files:
            year = extract_year(f)
            out_name = f"preprocessed_{year}" if year else f"preprocessed_{os.path.splitext(os.path.basename(f))[0]}"
            print(f"  Loading {os.path.basename(f)}...")
            try:
                df = pd.read_csv(f, low_memory=False)
                print(f"    Raw: {df.shape}")
                df = process_pbp(df, year=year)
                print(f"    Clean: {df.shape}")
                save(df, out_name)
            except Exception as e:
                print(f"    ERROR processing {os.path.basename(f)}: {e} — skipping")

    print(f"\nDone. Output in {os.path.abspath(OUTPUT_DIR)}/")