"""
OVERVIEW

Generates the exploratory project plots plus the final-report figures for the
NFL play-calling and game-outcome project.

This script now combines:
  1. The 10 original exploratory sketch plots saved in graphs/.
  2. The selected final-report figures from the separate fig scripts saved in
     final_report/graphs/.

OUTPUTS

  Plot files saved to graphs/:

  plot1.png  — Pass Probability by Down and Distance, 2019-2024
  plot4.png  — Situation → Play Type → Outcome, 2019-2024
  plot6.png  — Yards-Gained Violin Plot, 2019-2024
  plot7.png  — Team Pass Rate vs. Score State, 2019-2024
  plot9.png  — 4th Down Field Position Decision Map, 2019-2024
  plot10.png — 4th Down Decisions by Score State and Era, 2019-2024

  fig01_play_type_distribution.png                 — Pass, run, and punt counts
  fig04_pass_rate_by_score_bucket.png              — Pass rate by score bucket
  fig08_monte_carlo_confusion_matrix.png           — 2024 Monte Carlo confusion matrix
  fig09_monte_carlo_calibration.png                — Monte Carlo calibration chart
  fig10_predicted_probability_vs_actual_margin.png — Predicted probability vs. actual margin

INPUT FILES

Preprocessed play-by-play CSVs, one per season. Place them in:

  data_organized/reduced_data/preprocessed_YYYY.csv

The exploratory plots use the 2019-2024 files because those are the most relevant
for the current report's play-calling analysis. The final-report figure functions load
all available preprocessed_YYYY.csv files when matching the original fig scripts.

Expected columns in each CSV:

  game_id            — unique game identifier string
  season             — integer season year
  week               — integer week number
  posteam            — abbreviation of the team on offense
  home_team          — abbreviation of the home team
  away_team          — abbreviation of the away team
  play_type          — "pass", "run", or "punt"
  play_type_binary   — 1 if pass, 0 if run (NaN for punts)
  down               — integer 1-4
  ydstogo            — yards needed for a first down
  yardline_100       — yards from the offense's own goal line (1-99)
  score_differential — offense score minus defense score at snap
  score_bucket       — categorical score-state bucket
  yards_gained       — net yards on the play
  pass_length        — "short" or "deep" for pass plays when available
  touchdown          — 1 if the play scored a touchdown, else 0
  turnover           — 1 if the play ended in a turnover, else 0

SETUP

Requires Python 3.9+ and the following packages:

  pip install matplotlib seaborn scipy numpy pandas

USAGE

1. Place this script in the project root, or run it from the project root.
2. Confirm the preprocessed CSVs are in data_organized/reduced_data/.
3. Run:

       python create_plots.py

4. Check graphs/ for exploratory outputs and final_report/graphs/ for the
   final-report figure outputs.
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.stats import gaussian_kde
warnings.filterwarnings("ignore")

# Accessible color palette (no red-green confusion)
PASS_COLOR = "#2563EB"      # Bright Blue
RUN_COLOR  = "#ED3A3A"      # Purple (replaces red)
NEUTRAL    = "#64748B"      # Slate (darker, better contrast)
BG         = "#F8FAFC"      # Light background
ACCENT     = "#F59E0B"      # Amber
TERTIARY   = "#0891B2"      # Teal (replaces green)
SECONDARY  = "#6366F1"      # Indigo

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.edgecolor": "#CBD5E1", "axes.labelcolor": "#1E293B",
    "xtick.color": "#475569", "ytick.color": "#475569",
    "text.color": "#1E293B", "grid.color": "#E2E8F0",
    "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "graphs")
REPORT_OUT = os.path.join(SCRIPT_DIR, "final_report", "graphs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(REPORT_OUT, exist_ok=True)

# load data 
UPLOAD = SCRIPT_DIR
years  = [2019, 2020, 2021, 2022, 2023, 2024]
frames = []
for y in years:
    p = os.path.join(SCRIPT_DIR, "data_organized", "reduced_data", f"preprocessed_{y}.csv")
    if os.path.exists(p):
        frames.append(pd.read_csv(p))
        print(f"Loaded {y}: {len(frames[-1]):,} rows")

if not frames:
    raise FileNotFoundError("No preprocessed_YYYY.csv files found in uploads folder.")

df = pd.concat(frames, ignore_index=True)
print(f"\nTotal rows loaded: {len(df):,}")

# shared subsets
run_pass = df[df["play_type"].isin(["run", "pass"])].copy()
passes   = df[df["play_type"] == "pass"].copy()

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  → saved {name}")


# Plot 1  Down × Distance Heatmap
def plot1():
    rp = run_pass.copy()
    rp["ydstogo_clip"] = rp["ydstogo"].clip(1, 15)
    pivot = (
        rp.groupby(["down", "ydstogo_clip"])["play_type_binary"]
          .mean()
          .unstack(level="ydstogo_clip")
    )
    pivot = pivot.reindex(index=[1, 2, 3, 4])

    fig, ax = plt.subplots(figsize=(12, 4.5))
    cmap = sns.color_palette("coolwarm_r", as_cmap=True)  # Blue-to-warm gradient
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, vmin=0.2, vmax=0.95,
        annot=True, fmt=".0%", annot_kws={"size": 8, "weight": "bold"},
        xticklabels=[str(c) if c < 15 else "15+" for c in pivot.columns],
        yticklabels=["1st", "2nd", "3rd", "4th"],
        linewidths=0.5, linecolor="#CBD5E1",
        cbar_kws={"label": "Pass Probability"},
    )
    ax.set_xlabel("Yards to Go (15+ clipped)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Down", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Pass Probability by Down and Distance  ({years[0]}–{years[-1]})",
        fontsize=12, fontweight="bold", pad=10
    )
    n = f"{len(rp):,}"
    ax.text(0.99, 1.015, f"n = {n} run/pass plays", transform=ax.transAxes,
            fontsize=7, ha="right", color=NEUTRAL)
    save(fig, "plot1.png")


# Plot 4  Situation → Play Type → Outcome stacked bars 
def plot4():
    # bucket order: most negative → most positive
    bucket_order = ["down_big", "down_2td", "down_1td", "down_fg",
                    "tied", "up_fg", "up_1td", "up_big"]
    bucket_labels = {
        "down_big": "Trail 15+", "down_2td": "Trail 2 TD",
        "down_1td": "Trail 1 TD", "down_fg":  "Trail FG",
        "tied":     "Tied",       "up_fg":    "Lead FG",
        "up_1td":   "Lead 1 TD", "up_big":   "Lead 15+",
    }
    rp = run_pass.copy()
    rp = rp[rp["score_bucket"].isin(bucket_order)]

    # panel 2: pass rate per bucket
    pass_rate = rp.groupby("score_bucket")["play_type_binary"].mean().reindex(bucket_order)

    # panel 3: outcome = did the play gain positive yards?
    rp["outcome"] = pd.cut(
        rp["yards_gained"],
        bins=[-999, 0, 6, 999],
        labels=["No Gain / Loss", "Short Gain (1–6)", "Big Gain (7+)"]
    )
    outcome_dist = (
        rp.groupby(["score_bucket", "outcome"], observed=True)
          .size()
          .unstack(fill_value=0)
          .div(rp.groupby("score_bucket").size(), axis=0)
          .reindex(bucket_order)
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), gridspec_kw={"wspace": 0.08})

    # Panel 1 – situation bar (using distinct colors)
    ax = axes[0]
    sit_colors = [PASS_COLOR if "down" in b else (NEUTRAL if b == "tied" else RUN_COLOR)
                  for b in bucket_order]
    bars = ax.barh(range(len(bucket_order)), [1]*len(bucket_order), color=sit_colors, edgecolor="white", linewidth=1.5)
    for i, b in enumerate(bucket_order):
        ax.text(0.5, i, bucket_labels[b], ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold")
    ax.axis("off")
    ax.set_title("Game Situation", fontsize=10, fontweight="bold", pad=10)

    # Panel 2 – pass rate (improved spacing and contrast)
    ax = axes[1]
    for i, (b, pr) in enumerate(zip(bucket_order, pass_rate)):
        ax.barh(i, pr,       color=PASS_COLOR, edgecolor="white", linewidth=1.5)
        ax.barh(i, 1 - pr, left=pr, color=RUN_COLOR,  edgecolor="white", linewidth=1.5)
        if pr > 0.15:
            ax.text(pr / 2, i, f"{pr:.0%}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        if (1-pr) > 0.15:
            ax.text(pr+(1-pr)/2, i, f"{1-pr:.0%}", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax.axis("off")
    ax.set_title("Play Type (Pass / Run)", fontsize=10, fontweight="bold", pad=10)

    # Panel 3 – outcome distribution (distinct colors)
    ax = axes[2]
    out_cols   = ["No Gain / Loss", "Short Gain (1–6)", "Big Gain (7+)"]
    out_colors = [NEUTRAL, ACCENT, PASS_COLOR]  # Gray, Amber, Blue (no red/green)
    for i, b in enumerate(bucket_order):
        left = 0
        for col, color in zip(out_cols, out_colors):
            v = outcome_dist.loc[b, col] if col in outcome_dist.columns else 0
            ax.barh(i, v, left=left, color=color, edgecolor="white", linewidth=1.5)
            if v > 0.10:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
            left += v
    ax.axis("off")
    ax.set_title("Outcome", fontsize=10, fontweight="bold", pad=10)

    # legend with improved spacing
    handles = [
        mpatches.Patch(color=PASS_COLOR, label="Pass"),
        mpatches.Patch(color=RUN_COLOR,  label="Run"),
        mpatches.Patch(color=PASS_COLOR, label="Big Gain (7+)"),
        mpatches.Patch(color=ACCENT,     label="Short Gain"),
        mpatches.Patch(color=NEUTRAL,    label="No Gain / Loss"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=True, 
               bbox_to_anchor=(0.5, -0.05), fancybox=True, framealpha=0.95)
    fig.suptitle(
        f"Situation → Play Type → Outcome  ({years[0]}–{years[-1]})",
        fontsize=12, fontweight="bold"
    )
    save(fig, "plot4.png")


# Plot 6  Yards-Gained Violin by Play Type 
def plot6():
    """
    Violin of yards gained per play type — the 'expected value' of each call.
    Replaces the sportsbook EV violin (no odds data) with an in-data analog.
    """
    rp = run_pass.copy()
    rp["yards_gained"] = rp["yards_gained"].clip(-10, 30)

    fig, ax = plt.subplots(figsize=(10, 6))
    data   = [rp.loc[rp["play_type"] == "pass", "yards_gained"].dropna().values,
              rp.loc[rp["play_type"] == "run",  "yards_gained"].dropna().values]
    colors = [PASS_COLOR, RUN_COLOR]  # Blue & Purple
    labels = ["Pass", "Run"]

    parts = ax.violinplot(data, positions=[0, 1], showmedians=True, showextrema=False)
    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color); pc.set_alpha(0.60)
    parts["cmedians"].set_color("#1E293B"); parts["cmedians"].set_linewidth(2.5)

    for i, (arr, color, lbl) in enumerate(zip(data, colors, labels)):
        mean_val = np.mean(arr)
        ax.scatter([i], [mean_val], color=color, s=100, zorder=6,
                   marker="D", edgecolors="white", linewidths=1.2)
        ax.text(i, mean_val + 1.2, f"mean {mean_val:.2f} yds",
                ha="center", fontsize=9, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor=color, linewidth=1))

    ax.axhline(0, color=NEUTRAL, lw=2, ls="--", label="Zero yards", alpha=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pass", "Run"], fontsize=11, fontweight="bold")
    ax.set_ylabel("Yards Gained (clipped −10 to +30)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Distribution of Yards Gained by Play Type ({years[0]}–{years[-1]})",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.legend(fontsize=9, loc="lower left"); ax.grid(True, axis="y", alpha=0.3)
    save(fig, "plot6.png")


# Plot 7 Pass Rate vs Score Differential Scatter (team-game level) 
def plot7():
    """
    For each (team, game) pair: plot score differential vs pass rate.
    Shows how team pass tendencies shift with game situation.
    """
    rp = run_pass.dropna(subset=["score_differential", "play_type_binary", "game_id", "posteam"]).copy()
    game_team = (
        rp.groupby(["game_id", "posteam"])
          .agg(pass_rate=("play_type_binary", "mean"),
               avg_diff=("score_differential", "mean"),
               n_plays=("play_type_binary", "count"))
          .reset_index()
    )
    game_team = game_team[game_team["n_plays"] >= 10]

    # bin avg_diff for color
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sc = ax.scatter(
        game_team["avg_diff"], game_team["pass_rate"],
        c=game_team["avg_diff"], cmap="coolwarm",
        s=game_team["n_plays"] * 0.9,
        alpha=0.50, edgecolors="white", linewidths=0.5, vmin=-30, vmax=30
    )

    # trend line
    m, b = np.polyfit(game_team["avg_diff"], game_team["pass_rate"], 1)
    xs = np.linspace(game_team["avg_diff"].min(), game_team["avg_diff"].max(), 200)
    ax.plot(xs, m*xs + b, color="#1E293B", lw=2.5, ls="-", label=f"Trend (slope = {m:.4f})", alpha=0.8)

    ax.axhline(0.5, color=NEUTRAL, lw=1.5, ls="--", alpha=0.7)
    ax.axvline(0, color=NEUTRAL, lw=1.5, ls="--", alpha=0.7)
    ax.set_xlabel("Average Score Differential During Game (points)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Team Pass Rate for that Game", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Team Pass Rate vs. Score State ({years[0]}–{years[-1]})\n"
        "Each point = one team·game; size = number of plays",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.legend(fontsize=9, loc="upper right")
    cbar = plt.colorbar(sc, ax=ax, label="Avg score differential", shrink=0.85)
    cbar.set_label("Avg score differential", fontsize=9, fontweight="bold")
    ax.grid(True, alpha=0.3)
    save(fig, "plot7.png")


# Plot  Field Position Decision Zone Map
def plot9():
    fourth = df[df["down"] == 4].dropna(subset=["play_type", "yardline_100"]).copy()
    # yardline_100: 1 = opponent's 1-yard line, 99 = own 1-yard line
    # Convert to "standard field position" where 50 = midfield
    # Bin by yardline_100
    fourth["yd_bin"] = pd.cut(fourth["yardline_100"], bins=range(0, 105, 5),
                               labels=[f"{i}-{i+5}" for i in range(0, 100, 5)])
    fourth["decision"] = fourth["play_type"].map({"punt":"Punt","pass":"Go For It","run":"Go For It"})
    decision_pcts = (
        fourth.groupby(["yd_bin", "decision"], observed=True)
              .size().unstack(fill_value=0)
    )
    decision_pcts = decision_pcts.div(decision_pcts.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        f"4th Down Decision Zones by Field Position  ({years[0]}–{years[-1]})",
        fontsize=12, fontweight="bold", pad=12
    )

    # Draw field
    field = plt.Rectangle((0, 0), 100, 1, color="#16A34A", zorder=0)
    ax.add_patch(field)
    for xpos, lbl in [(0,"Own\nEnd Zone"),(90,"Opp\nEnd Zone")]:
        ez = plt.Rectangle((xpos, 0), 10, 1, color="#166534", zorder=1)
        ax.add_patch(ez)
        ax.text(xpos+5, 0.5, lbl, ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")
    for yd in range(10, 100, 10):
        ax.axvline(yd, color="white", lw=0.8, alpha=0.45, zorder=2)

    # Draw decision bars on top of field (improved spacing and colors)
    bins = list(range(0, 100, 5))
    for i, bin_label in enumerate(decision_pcts.index):
        x0 = bins[i] if i < len(bins) else bins[-1]
        punt_pct = decision_pcts.loc[bin_label, "Punt"] if "Punt" in decision_pcts.columns else 0
        go_pct   = decision_pcts.loc[bin_label, "Go For It"] if "Go For It" in decision_pcts.columns else 0
        # fill bar: blue=punt, purple=go
        ax.bar(x0, punt_pct, width=5, bottom=0, color=PASS_COLOR, alpha=0.70, align="edge", zorder=3, edgecolor="white", linewidth=0.5)
        ax.bar(x0, go_pct,   width=5, bottom=punt_pct, color=RUN_COLOR, alpha=0.70, align="edge", zorder=3, edgecolor="white", linewidth=0.5)

    # yard labels (improved positioning)
    for yd in range(10, 100, 10):
        label_text = f"{yd}" if yd <= 50 else f"{100-yd}"
        ax.text(yd, -0.14, label_text,
                ha="center", fontsize=8, color=NEUTRAL, fontweight="bold", transform=ax.transData)

    ax.text(50, -0.28, "← Own territory | Opponent territory →",
            ha="center", fontsize=8, color=NEUTRAL, fontweight="bold", transform=ax.transData)

    handles = [mpatches.Patch(color=PASS_COLOR, alpha=0.85, label="Punt/Field Goal"),
               mpatches.Patch(color=RUN_COLOR,  alpha=0.85, label="Go For It (pass or run)")]
    ax.legend(handles=handles, loc="upper center", fontsize=9, frameon=True, fancybox=True, framealpha=0.95,
              bbox_to_anchor=(0.5, 1.08), ncol=2, edgecolor="#CBD5E1")
    save(fig, "plot9.png")


# Plot 10  4th Down by Quarter + Score State 
def plot10():
    fourth = df[df["down"] == 4].dropna(subset=["play_type", "score_bucket"]).copy()
    fourth["decision"] = fourth["play_type"].map(
        {"punt": "Punt", "pass": "Go For It", "run": "Go For It"}
    )

    # Derive quarter from 'time' column if present, else use week as proxy
    if "time" in fourth.columns:
        # time is MM:SS in quarter; we can't directly get quarter without a quarter column
        # Use score_bucket split by half of ydstogo as rough proxy for urgency
        pass
    # Since we don't have a quarter column, split by week (early season vs late)
    # as a proxy for "urgency". Instead label by score_bucket halves.
    bucket_order = ["down_big","down_2td","down_1td","down_fg","tied","up_fg","up_1td","up_big"]
    bucket_labels = {
        "down_big":"Trail 15+","down_2td":"Trail 2TD","down_1td":"Trail 1TD","down_fg":"Trail FG",
        "tied":"Tied","up_fg":"Lead FG","up_1td":"Lead 1TD","up_big":"Lead 15+",
    }
    fourth = fourth[fourth["score_bucket"].isin(bucket_order)]

    seasons = sorted(fourth["season"].unique())
    # group into 3 eras for panel variety
    era_map = {}
    for s in seasons:
        if s <= 2020:   era_map[s] = "2019–2020"
        elif s <= 2022: era_map[s] = "2021–2022"
        else:           era_map[s] = "2023–2024"
    fourth["era"] = fourth["season"].map(era_map)
    eras = ["2019–2020","2021–2022","2023–2024"]

    out_cols   = ["Punt", "Go For It"]
    out_colors = [PASS_COLOR, RUN_COLOR]  # Blue & Purple

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    for ax, era in zip(axes, eras):
        sub = fourth[fourth["era"] == era]
        dist = (
            sub.groupby(["score_bucket","decision"], observed=True)
               .size().unstack(fill_value=0)
               .reindex(bucket_order)
               .fillna(0)
        )
        dist = dist.div(dist.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

        bottoms = np.zeros(len(bucket_order))
        for col, color in zip(out_cols, out_colors):
            vals = dist[col].values if col in dist.columns else np.zeros(len(bucket_order))
            ax.bar(range(len(bucket_order)), vals, bottom=bottoms,
                   color=color, edgecolor="white", linewidth=1.5, width=0.7, alpha=0.85)
            for k, (v, b) in enumerate(zip(vals, bottoms)):
                if v > 0.10:  # Increased threshold to avoid crowding
                    ax.text(k, b + v/2, f"{v:.0%}", ha="center", va="center",
                            fontsize=8, color="white", fontweight="bold")
            bottoms += vals

        ax.set_title(era, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(range(len(bucket_order)))
        ax.set_xticklabels([bucket_labels[b] for b in bucket_order],
                           rotation=40, ha="right", fontsize=8, fontweight="semibold")
        ax.set_ylim(0, 1.05)
        if ax is axes[0]:
            ax.set_ylabel("Proportion of 4th Down Decisions", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3, linestyle="-", linewidth=0.5)

    handles = [mpatches.Patch(color=c, label=l) for c, l in zip(out_colors, out_cols)]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10, frameon=True,
               bbox_to_anchor=(0.5, -0.08), fancybox=True, framealpha=0.95, edgecolor="#CBD5E1")
    fig.suptitle(
        f"4th Down Decisions by Score State and Era ({years[0]}–{years[-1]})",
        fontsize=13, fontweight="bold", y=1.00
    )
    save(fig, "plot10.png")


# -----------------------------------------------------------------------------
# Final-report figures from the separate fig scripts
# -----------------------------------------------------------------------------

def save_report_current_figure(name):
    """Save the current matplotlib figure into final_report/graphs/."""
    output_path = os.path.join(REPORT_OUT, name)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → saved final_report/graphs/{name}")


def load_all_play_by_play():
    """Load all available preprocessed_YYYY.csv files for final-report figures."""
    reduced_dir = os.path.join(SCRIPT_DIR, "data_organized", "reduced_data")
    if not os.path.exists(reduced_dir):
        raise FileNotFoundError(f"Could not find data directory: {reduced_dir}")

    files = sorted(
        os.path.join(reduced_dir, filename)
        for filename in os.listdir(reduced_dir)
        if filename.startswith("preprocessed_") and filename.endswith(".csv")
    )

    if not files:
        raise FileNotFoundError(f"No preprocessed_*.csv files found in {reduced_dir}")

    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def report_fig01_play_type_distribution():
    """Final-report Figure 1: pass, run, and punt counts."""
    all_df = load_all_play_by_play()
    counts = all_df["play_type"].value_counts()

    plot_counts = counts.loc[counts.index.intersection(["pass", "run", "punt"])]
    plot_counts = plot_counts.reindex(["pass", "run", "punt"])

    plt.figure(figsize=(8, 5))
    colors = ["#4C72B0", "#DD8452", "#8172B2"]
    bars = plt.bar(plot_counts.index, plot_counts.values, color=colors)

    plt.title("Play Type Distribution (2000–2024)")
    plt.xlabel("Play Type")
    plt.ylabel("Number of Plays")

    for bar in bars:
        height = bar.get_height()
        pct = height / plot_counts.sum() * 100
        label_y = height + max(plot_counts.values) * 0.01
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{int(height):,}\n{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_report_current_figure("fig01_play_type_distribution.png")


def report_fig04_pass_rate_by_score_bucket():
    """Final-report Figure 4: pass rate by offensive score differential bucket."""
    all_df = load_all_play_by_play()
    rp = all_df[all_df["play_type"].isin(["run", "pass"])].copy()
    rp["is_pass"] = (rp["play_type"] == "pass").astype(int)

    bucket_order = [
        "down_big",
        "down_2td",
        "down_1td",
        "down_fg",
        "tied",
        "up_fg",
        "up_1td",
        "up_big",
    ]

    bucket_labels = {
        "down_big": "Down 15+",
        "down_2td": "Down 8–14",
        "down_1td": "Down 4–7",
        "down_fg": "Down 1–3",
        "tied": "Tied",
        "up_fg": "Up 1–3",
        "up_1td": "Up 4–7",
        "up_big": "Up 8+",
    }

    pass_rate_by_score_bucket = (
        rp.dropna(subset=["score_bucket"])
        .groupby("score_bucket")["is_pass"]
        .mean()
        .reindex(bucket_order)
    )

    labels = [bucket_labels[bucket] for bucket in pass_rate_by_score_bucket.index]

    plt.figure(figsize=(11, 5))
    colors = ["#4C72B0", "#DD8452", "#8172B2", "#55A868", "#C44E52", "#64B5CD", "#7F7F7F", "#B482BD"]
    bars = plt.bar(labels, pass_rate_by_score_bucket.values, color=colors)

    plt.title("Pass Rate by Score Differential Bucket")
    plt.xlabel("Offense Score Differential")
    plt.ylabel("Pass Rate")
    plt.ylim(0, 1)
    plt.xticks(rotation=35, ha="right")

    for bar, value in zip(bars, pass_rate_by_score_bucket.values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.0%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    save_report_current_figure("fig04_pass_rate_by_score_bucket.png")


def make_game_level_data(model_df):
    """Summarize play-by-play rows into one final-margin row per game."""
    model_df = model_df.copy()
    model_df["row_order"] = np.arange(len(model_df))

    last_play = model_df.sort_values("row_order").groupby("game_id", as_index=False).tail(1).copy()

    last_play["home_margin"] = np.where(
        last_play["posteam"] == last_play["home_team"],
        last_play["score_differential"],
        -last_play["score_differential"],
    )

    games = last_play.dropna(subset=["home_margin"]).copy()
    games["home_win"] = (games["home_margin"] > 0).astype(int)

    return games[["game_id", "season", "week", "home_team", "away_team", "home_margin", "home_win"]]


def train_team_ratings(games, test_season=2024):
    """Train simple team-strength ratings from average point differential."""
    train = games[games["season"] < test_season].copy()
    rows = []

    for _, row in train.iterrows():
        rows.append({"team": row["home_team"], "point_diff": row["home_margin"]})
        rows.append({"team": row["away_team"], "point_diff": -row["home_margin"]})

    ratings = pd.DataFrame(rows).groupby("team")["point_diff"].mean()
    home_field_advantage = train["home_margin"].mean()
    margin_sd = train["home_margin"].std()

    return ratings, home_field_advantage, margin_sd


def monte_carlo_predictions(games, test_season=2024, n_sims=1000, seed=42):
    """Generate home-win probabilities using a simple Monte Carlo simulation."""
    rng = np.random.default_rng(seed)
    ratings, home_adv, margin_sd = train_team_ratings(games, test_season)
    test = games[games["season"] == test_season].copy()

    test["expected_home_margin"] = (
        test["home_team"].map(ratings).fillna(0)
        - test["away_team"].map(ratings).fillna(0)
        + home_adv
    )

    probabilities = []
    for _, row in test.iterrows():
        simulated_margins = rng.normal(
            loc=row["expected_home_margin"],
            scale=margin_sd,
            size=n_sims,
        )
        probabilities.append(np.mean(simulated_margins > 0))

    test["home_win_probability"] = probabilities
    test["predicted_home_win"] = (test["home_win_probability"] >= 0.50).astype(int)

    return test


def get_monte_carlo_predictions():
    """Shared loader for the final-report Monte Carlo figures."""
    all_df = load_all_play_by_play()
    games = make_game_level_data(all_df)
    return monte_carlo_predictions(games, test_season=2024, n_sims=1000, seed=42)


def report_fig08_monte_carlo_confusion_matrix():
    """Final-report Figure 8: confusion matrix for 2024 home-win predictions."""
    preds = get_monte_carlo_predictions()

    actual = preds["home_win"].astype(int)
    predicted = preds["predicted_home_win"].astype(int)

    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())

    matrix = np.array([[tn, fp], [fn, tp]])

    plt.figure(figsize=(6, 5))
    im = plt.imshow(matrix)

    plt.title("2024 Monte Carlo Confusion Matrix")
    plt.xlabel("Predicted Result")
    plt.ylabel("Actual Result")

    plt.xticks([0, 1], ["Away Win", "Home Win"])
    plt.yticks([0, 1], ["Away Win", "Home Win"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=14)

    cbar = plt.colorbar(im)
    cbar.set_label("Number of Games")

    save_report_current_figure("fig08_monte_carlo_confusion_matrix.png")


def report_fig09_monte_carlo_calibration():
    """Final-report Figure 9: predicted vs. actual home-win calibration."""
    preds = get_monte_carlo_predictions()

    bins = np.linspace(0, 1, 6)
    preds["prob_bin"] = pd.cut(preds["home_win_probability"], bins=bins, include_lowest=True)

    calibration = (
        preds.groupby("prob_bin", observed=True)
        .agg(
            avg_predicted_prob=("home_win_probability", "mean"),
            actual_home_win_rate=("home_win", "mean"),
            games=("game_id", "count"),
        )
        .reset_index()
    )

    plt.figure(figsize=(7, 6))
    plt.plot(
        calibration["avg_predicted_prob"],
        calibration["actual_home_win_rate"],
        marker="o",
        label="Actual by bin",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

    for _, row in calibration.iterrows():
        plt.text(
            row["avg_predicted_prob"] + 0.01,
            row["actual_home_win_rate"],
            f'n={int(row["games"])}',
            fontsize=8,
            ha="left",
            va="bottom",
        )

    plt.title("Monte Carlo Calibration: Predicted vs Actual Home Wins")
    plt.xlabel("Average Predicted Home Win Probability")
    plt.ylabel("Actual Home Win Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()

    save_report_current_figure("fig09_monte_carlo_calibration.png")


def report_fig10_probability_vs_actual_margin():
    """Final-report Figure 10: predicted home-win probability vs. actual margin."""
    preds = get_monte_carlo_predictions()

    plt.figure(figsize=(9, 5))
    plt.scatter(preds["home_win_probability"], preds["home_margin"], alpha=0.65)

    plt.axhline(0, linestyle="--", linewidth=1)
    plt.axvline(0.5, linestyle="--", linewidth=1)

    plt.title("Predicted Home Win Probability vs Actual Home Margin")
    plt.xlabel("Predicted Home Win Probability")
    plt.ylabel("Actual Home Margin")

    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    save_report_current_figure("fig10_predicted_probability_vs_actual_margin.png")


def report_fig_ev_roi_analysis():
    """Final-report: 2024 Expected Value Betting Analysis with ROI visualization."""
    from matplotlib.gridspec import GridSpec
    
    # Load betting analysis data
    betting_file = os.path.join(SCRIPT_DIR, "final_report", "machine learning + expected vals", 
                                "2024_betting_analysis.csv")
    if not os.path.exists(betting_file):
        print(f"  ⚠ Betting analysis file not found: {betting_file}")
        return
    
    df = pd.read_csv(betting_file)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Cumulative ROI Over Season
    ax1 = fig.add_subplot(gs[0, :])
    df_sorted = df.sort_values('week').copy()
    df_sorted['cumulative_return'] = df_sorted['actual_return'].cumsum()
    
    weeks = df_sorted['week'].values
    cumulative_returns = df_sorted['cumulative_return'].values
    roi_pct = (cumulative_returns / ((np.arange(len(cumulative_returns)) + 1) * 100)) * 100
    
    ax1.plot(weeks, cumulative_returns, marker='o', linewidth=2.5, markersize=6, color=ACCENT, label='Cumulative Return ($)')
    ax1.axhline(y=0, color=RUN_COLOR, linestyle='--', linewidth=1.5, alpha=0.7, label='Break-even')
    ax1.fill_between(weeks, cumulative_returns, 0, alpha=0.2, color=ACCENT)
    ax1.set_xlabel('Week', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Return ($)', fontsize=12, fontweight='bold')
    ax1.set_title('Cumulative ROI Over 2024 NFL Season', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Add final stats text
    final_return = cumulative_returns[-1]
    final_roi = roi_pct[-1]
    ax1.text(0.98, 0.95, f'Final Return: ${final_return:.2f}\nROI: {final_roi:.2f}%', 
             transform=ax1.transAxes, fontsize=11, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor=BG, alpha=0.9, edgecolor='#CBD5E1'))
    
    # 2. Expected Value Distribution
    ax2 = fig.add_subplot(gs[1, 0])
    max_ev = df[['home_ev', 'away_ev']].max(axis=1)
    ax2.hist(max_ev, bins=30, color=PASS_COLOR, alpha=0.7, edgecolor='#1E293B')
    ax2.axvline(x=0, color=RUN_COLOR, linestyle='--', linewidth=2, label='Break-even')
    ax2.axvline(x=max_ev.mean(), color=TERTIARY, linestyle='--', linewidth=2, label=f'Mean EV: ${max_ev.mean():.2f}')
    ax2.set_xlabel('Expected Value ($)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax2.set_title('Distribution of Maximum Expected Values', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Actual Returns by Suggested Bet
    ax3 = fig.add_subplot(gs[1, 1])
    bet_returns = df.groupby('suggested_bet')['actual_return'].agg(['sum', 'count', 'mean'])
    colors = {'Home': PASS_COLOR, 'Away': SECONDARY, 'No Bet': NEUTRAL}
    bar_colors = [colors.get(bet, NEUTRAL) for bet in bet_returns.index]
    
    x_pos = np.arange(len(bet_returns))
    bars = ax3.bar(x_pos, bet_returns['sum'], color=bar_colors, alpha=0.7, edgecolor='#1E293B', linewidth=1.5)
    ax3.axhline(y=0, color=RUN_COLOR, linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.set_ylabel('Total Return ($)', fontsize=11, fontweight='bold')
    ax3.set_title('Total Returns by Bet Type', fontsize=12, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bet_returns.index)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, bet_returns['sum'])):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'${val:.0f}\n(n={int(bet_returns["count"].iloc[i])})',
                ha='center', va='bottom' if height > 0 else 'top', fontsize=10, fontweight='bold')
    
    # 4. Win Rate on Positive EV Bets
    ax4 = fig.add_subplot(gs[2, 0])
    positive_ev_bets = df[df['suggested_bet'] != 'No Bet'].copy()
    positive_ev_bets['is_win'] = 0
    positive_ev_bets.loc[positive_ev_bets['actual_return'] > 0, 'is_win'] = 1
    
    win_rate_by_bet = positive_ev_bets.groupby('suggested_bet').agg({
        'is_win': ['sum', 'count']
    }).reset_index()
    win_rate_by_bet.columns = ['bet_type', 'wins', 'total']
    win_rate_by_bet['win_pct'] = (win_rate_by_bet['wins'] / win_rate_by_bet['total'] * 100).round(1)
    
    bars = ax4.bar(win_rate_by_bet['bet_type'], win_rate_by_bet['win_pct'], 
                   color=[colors.get(bt, NEUTRAL) for bt in win_rate_by_bet['bet_type']], 
                   alpha=0.7, edgecolor='#1E293B', linewidth=1.5)
    ax4.axhline(y=50, color=RUN_COLOR, linestyle='--', linewidth=1.5, alpha=0.7, label='50% (Fair)')
    ax4.set_ylabel('Win Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Win Rate on Positive EV Bets', fontsize=12, fontweight='bold')
    ax4.set_ylim([0, 100])
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add labels
    for bar, row in zip(bars, win_rate_by_bet.itertuples()):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{row.win_pct:.1f}%\n({int(row.wins)}/{int(row.total)})',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 5. Expected Value vs Actual Returns Scatter Plot
    ax5 = fig.add_subplot(gs[2, 1])
    plot_df = df[df['suggested_bet'] != 'No Bet'].copy()
    plot_df['max_ev'] = plot_df[['home_ev', 'away_ev']].max(axis=1)
    
    scatter = ax5.scatter(plot_df['max_ev'], plot_df['actual_return'], 
                         c=plot_df['actual_return'], cmap='RdYlGn', s=80, alpha=0.6, 
                         edgecolor='#1E293B', linewidth=0.5)
    ax5.axhline(y=0, color=RUN_COLOR, linestyle='--', linewidth=1.5, alpha=0.7)
    ax5.axvline(x=0, color=RUN_COLOR, linestyle='--', linewidth=1.5, alpha=0.7)
    
    # Add trend line
    if len(plot_df) > 1:
        z = np.polyfit(plot_df['max_ev'], plot_df['actual_return'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(plot_df['max_ev'].min(), plot_df['max_ev'].max(), 100)
        ax5.plot(x_line, p(x_line), "k--", alpha=0.5, linewidth=2, label='Trend')
    
    ax5.set_xlabel('Expected Value ($)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Actual Return ($)', fontsize=11, fontweight='bold')
    ax5.set_title('Expected Value vs Actual Returns', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax5)
    cbar.set_label('Actual Return ($)', fontsize=10, fontweight='bold')
    
    # Overall title
    fig.suptitle('2024 NFL Expected Value Betting Analysis - ROI & Results', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    save_report_current_figure("fig_ev_roi_analysis.png")
    
    # Print summary statistics
    print(f"\n  2024 Expected Value Betting Analysis Summary:")
    print(f"    Total Games: {len(df)}")
    print(f"    Total Bets Placed: {len(df[df['suggested_bet'] != 'No Bet'])}")
    print(f"    Total Return: ${df['actual_return'].sum():.2f}")
    print(f"    ROI: {final_roi:.2f}%")


# run all 
if __name__ == "__main__":
    print("\nGenerating exploratory plots from real data...")
    plot1();  print("1/10 exploratory plots done")
    plot2();  print("2/10 exploratory plots done")
    plot3();  print("3/10 exploratory plots done")
    plot4();  print("4/10 exploratory plots done")
    plot5();  print("5/10 exploratory plots done")
    plot6();  print("6/10 exploratory plots done")
    plot7();  print("7/10 exploratory plots done")
    plot8();  print("8/10 exploratory plots done")
    plot9();  print("9/10 exploratory plots done")
    plot10(); print("10/10 exploratory plots done")

    print("\nGenerating final-report figures from fig scripts...")
    report_fig01_play_type_distribution();          print("1/6 final-report figures done")
    report_fig04_pass_rate_by_score_bucket();       print("2/6 final-report figures done")
    report_fig08_monte_carlo_confusion_matrix();    print("3/6 final-report figures done")
    report_fig09_monte_carlo_calibration();         print("4/6 final-report figures done")
    report_fig10_probability_vs_actual_margin();    print("5/6 final-report figures done")
    report_fig_ev_roi_analysis();                   print("6/6 final-report figures done")

    print(f"\nExploratory plots saved to {OUT}/")
    print(f"Final-report figures saved to {REPORT_OUT}/")
