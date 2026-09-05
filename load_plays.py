import psycopg2
import csv
import glob
import io
import os
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_GLOB = os.path.join(REPO_ROOT, "nfl-elo-monte-carlo", "processed_data", "preprocessed_*.csv")

# Columns typed integer in the plays table. pandas writes these as floats
# ("1.0"), which COPY rejects, so they get trimmed back to "1" on the way in.
INT_COLUMNS = {
    "down", "ydstogo", "touchdown", "season", "week",
    "pass_length_encoded", "play_type_binary",
}

# preprocess_data.py stringifies pass_length, so missing values arrive as the
# literal text "nan" rather than an empty field.
NULL_TOKENS = {"nan", "NaN", "None", "<NA>"}


def normalize(filepath):
    """Return an in-memory CSV (no header) with values COPY will accept."""
    buf = io.StringIO()
    with open(filepath, "r", newline="") as f:
        reader = csv.reader(f)
        writer = csv.writer(buf, lineterminator=chr(10))
        header = next(reader)
        int_idx = {i for i, name in enumerate(header) if name in INT_COLUMNS}
        for row in reader:
            for i, value in enumerate(row):
                if value in NULL_TOKENS:
                    row[i] = ""
                elif i in int_idx and value.endswith(".0"):
                    row[i] = value[:-2]
            writer.writerow(row)
    buf.seek(0)
    return buf

conn = psycopg2.connect(
    host=os.getenv("DB_HOST"),
    database=os.getenv("DB_NAME"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD")
)
cur = conn.cursor()

csv_files = sorted(glob.glob(DATA_GLOB))
print(f"Found {len(csv_files)} files")

for filepath in csv_files:
    print(f"Loading {os.path.basename(filepath)}...")
    cur.copy_expert("COPY plays FROM STDIN WITH CSV", normalize(filepath))
    conn.commit()

cur.execute("SELECT COUNT(*) FROM plays")
total = cur.fetchone()[0]
print(f"Total rows loaded: {total}")

cur.close()
conn.close()