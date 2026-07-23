# import pandas as pd

# years = range(2000, 2025)

# # Play-by-play
# for year in years:
#     url = f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz"
#     print(f"Downloading PBP {year}...")
#     df = pd.read_csv(url, compression="gzip", low_memory=False)
#     df.to_csv(f"pbp_{year}.csv", index=False)

# # Schedules (all years in one file)
# sched = pd.read_csv("https://github.com/nflverse/nflverse-data/releases/download/schedules/schedules.csv")
# sched.to_csv("schedules.csv", index=False)

# # Player stats - weekly
# for year in years:
#     url = f"https://github.com/nflverse/nflverse-data/releases/download/player_stats/player_stats_{year}.csv.gz"
#     df = pd.read_csv(url, compression="gzip")
#     df.to_csv(f"player_stats_{year}.csv", index=False)

"""
Scrape locally saved Pro-Football-Reference HTML pages.

WORKFLOW
--------
1. In your browser, go to a PFR page, e.g.:
     https://www.pro-football-reference.com/years/2017/passing.htm
2. Save the page (Ctrl+S) as an HTML file, e.g. passing_2017.html
3. Run this script on the saved file(s)

USAGE
-----
  # Single file:
  python scrape_local_pfr.py --file passing_2017.html --table passing

  # Batch — scrape every HTML file in a folder:
  python scrape_local_pfr.py --folder ./html_pages

  # List table IDs found in a file (useful for discovery):
  python scrape_local_pfr.py --file passing_2017.html --list-tables

TABLE IDs (most common PFR pages)
-----------------------------------
  passing.htm       -> passing, passing_post
  rushing.htm       -> rushing, rushing_post
  receiving.htm     -> receiving, receiving_post
  defense.htm       -> defense, defense_post
  scoring.htm       -> scoring, scoring_post
  kicking.htm       -> kicking, kicking_post
  returns.htm       -> returns, returns_post
  years/<y>/        -> AFC, NFC, team_stats
  games.htm         -> games
  draft.htm         -> drafts
"""

import argparse
import os
import re
from bs4 import BeautifulSoup, Comment
import pandas as pd

OUTPUT_DIR = "./pfr_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Core parser ───────────────────────────────────────────────────────────────

def load_soup(filepath: str) -> BeautifulSoup:
    with open(filepath, "r", encoding="utf-8") as f:
        return BeautifulSoup(f.read(), "lxml")


def list_tables(soup: BeautifulSoup) -> list[str]:
    """Return all table IDs in a page (visible + comment-hidden)."""
    ids = []
    for t in soup.find_all("table"):
        ids.append(t.get("id", "(no id)"))
    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        cs = BeautifulSoup(comment, "lxml")
        for t in cs.find_all("table"):
            tid = t.get("id")
            if tid:
                ids.append(f"{tid} (hidden in comment)")
    return ids


def extract_table(soup: BeautifulSoup, table_id: str) -> pd.DataFrame:
    """Extract a table by ID, including comment-wrapped ones."""
    table = soup.find("table", id=table_id)

    if table is None:
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            if table_id in comment:
                cs = BeautifulSoup(comment, "lxml")
                table = cs.find("table", id=table_id)
                if table:
                    break

    if table is None:
        raise ValueError(f"Table '{table_id}' not found in this file.")

    # Parse headers
    headers = []
    thead = table.find("thead")
    if thead:
        last_row = thead.find_all("tr")[-1]
        headers = [th.get_text(strip=True) for th in last_row.find_all(["th", "td"])]

    # Parse rows, skip mid-table repeated headers
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        if "thead" in tr.get("class", []):
            continue
        cells = [td.get_text(strip=True) for td in tr.find_all(["th", "td"])]
        if any(c.strip() for c in cells):
            rows.append(cells)

    if not rows:
        return pd.DataFrame()

    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]

    cols = headers if len(headers) == ncols else [f"col_{i}" for i in range(ncols)]
    df = pd.DataFrame(rows, columns=cols)

    # Drop blank/separator rows (rows where all values are empty or match header)
    df = df[~df.apply(lambda r: r.astype(str).str.strip().eq("").all(), axis=1)]
    df = df[df.iloc[:, 0].astype(str) != cols[0]]  # drop repeated header rows
    return df.reset_index(drop=True)


# ── Filename helpers ──────────────────────────────────────────────────────────

# Map PFR URL slug -> (table_id, friendly_name)
SLUG_TABLE_MAP = {
    "passing":   [("passing", "passing"), ("passing_post", "passing_playoffs")],
    "rushing":   [("rushing", "rushing"), ("rushing_post", "rushing_playoffs")],
    "receiving": [("receiving", "receiving"), ("receiving_post", "receiving_playoffs")],
    "defense":   [("defense", "defense"), ("defense_post", "defense_playoffs")],
    "scoring":   [("scoring", "scoring"), ("scoring_post", "scoring_playoffs")],
    "kicking":   [("kicking", "kicking"), ("kicking_post", "kicking_playoffs")],
    "returns":   [("returns", "returns"), ("returns_post", "returns_playoffs")],
    "games":     [("games", "games")],
    "draft":     [("drafts", "draft")],
    "opp":       [("team_stats", "team_defense")],
    "index":     [("AFC", "standings_AFC"), ("NFC", "standings_NFC")],
}

def guess_tables(filename: str) -> list[tuple[str, str]]:
    """Guess which table IDs to extract based on the filename."""
    base = os.path.basename(filename).lower()
    for slug, mappings in SLUG_TABLE_MAP.items():
        if slug in base:
            return mappings
    return []

def guess_year(filename: str) -> str | None:
    match = re.search(r"(20\d{2}|19\d{2})", filename)
    return match.group(1) if match else None


# ── Single file ───────────────────────────────────────────────────────────────

def process_file(filepath: str, table_id: str = None, output_dir: str = OUTPUT_DIR):
    print(f"\nProcessing: {filepath}")
    soup = load_soup(filepath)
    year = guess_year(filepath)

    if table_id:
        # Explicit table ID provided
        mappings = [(table_id, table_id)]
    else:
        mappings = guess_tables(filepath)
        if not mappings:
            print("  Could not guess table IDs. Use --list-tables to see options, "
                  "then re-run with --table <id>")
            return

    for tid, friendly in mappings:
        try:
            df = extract_table(soup, tid)
            if df.empty:
                print(f"  [{tid}] No data found.")
                continue
            if year:
                df["season"] = year
            suffix = f"_{year}" if year else ""
            out = os.path.join(output_dir, f"{friendly}{suffix}.csv")
            df.to_csv(out, index=False)
            print(f"  [{tid}] {len(df)} rows -> {out}")
        except ValueError as e:
            print(f"  [{tid}] Skipped: {e}")


# ── Batch folder ──────────────────────────────────────────────────────────────

def process_folder(folder: str, output_dir: str = OUTPUT_DIR):
    html_files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith(".html") or f.endswith(".htm")
    ]
    if not html_files:
        print(f"No HTML files found in {folder}")
        return
    print(f"Found {len(html_files)} HTML files in {folder}")
    for filepath in sorted(html_files):
        process_file(filepath, output_dir=output_dir)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse locally saved PFR HTML pages into CSVs"
    )
    parser.add_argument("--file",        help="Path to a single saved HTML file")
    parser.add_argument("--folder",      help="Folder of saved HTML files (batch mode)")
    parser.add_argument("--table",       help="Specific table ID to extract (optional)")
    parser.add_argument("--list-tables", action="store_true",
                        help="List all table IDs found in --file and exit")
    parser.add_argument("--output",      default=OUTPUT_DIR,
                        help=f"Output directory (default: {OUTPUT_DIR})")
    args = parser.parse_args()

    if not args.file and not args.folder:
        parser.error("Provide --file or --folder")

    if args.list_tables:
        if not args.file:
            parser.error("--list-tables requires --file")
        soup = load_soup(args.file)
        tables = list_tables(soup)
        print(f"Tables found in {args.file}:")
        for t in tables:
            print(f"  {t}")
    elif args.file:
        process_file(args.file, table_id=args.table, output_dir=args.output)
    elif args.folder:
        process_folder(args.folder, output_dir=args.output)