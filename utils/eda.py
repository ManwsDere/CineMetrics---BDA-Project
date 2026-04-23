"""
utils/eda.py
━━━━━━━━━━━━
Exploratory Data Analysis + Data Cleaning pipeline.

Produces:
  - Cleaned DataFrames
  - 6 publication-quality chart images saved to static/img/
  - JSON-serialisable summary stats used by the Flask dashboard
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no GUI needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Consistent visual style ──────────────────────────────────────────────────
PALETTE   = ["#E50914", "#B81D24", "#F5A623", "#4A90E2", "#7ED321",
             "#9B59B6", "#1ABC9C", "#E74C3C", "#F39C12", "#2ECC71"]
BG_COLOR  = "#0D0D0D"
TEXT_COLOR = "#E0E0E0"

def _apply_dark_theme():
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    "#1A1A1A",
        "axes.edgecolor":    "#333333",
        "axes.labelcolor":   TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "grid.color":        "#2A2A2A",
        "grid.linestyle":    "--",
        "font.family":       "DejaVu Sans",
        "axes.titlesize":    14,
        "axes.labelsize":    11,
    })

# ── 1. Cleaning ──────────────────────────────────────────────────────────────
def clean_tmdb(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans TMDB dataframe:
      - Drops duplicates
      - Fills missing numerics with median
      - Removes movies with 0 budget or revenue
      - Adds log-scaled budget/revenue for modelling
    """
    df = df.drop_duplicates().copy()

    numeric_cols = ["budget", "revenue", "runtime", "vote_average",
                    "cast_popularity", "director_popularity"]
    for col in numeric_cols:
        if col in df.columns:
            df[col].fillna(df[col].median(), inplace=True)

    # Remove obvious outliers / data-entry errors
    df = df[(df["budget"] > 10_000) & (df["revenue"] > 10_000)]

    # Log features (useful for skewed distributions)
    df["log_budget"]  = np.log1p(df["budget"])
    df["log_revenue"] = np.log1p(df["revenue"])

    return df.reset_index(drop=True)


def clean_imdb(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans IMDb dataframe:
      - Drops nulls in review / sentiment
      - Strips whitespace from reviews
    """
    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["review"] = df["review"].str.strip()
    df["sentiment"] = df["sentiment"].astype(int)
    return df.reset_index(drop=True)


# ── 2. Summary Stats ─────────────────────────────────────────────────────────
def summary_stats(tmdb: pd.DataFrame, imdb: pd.DataFrame) -> dict:
    """Returns a dict of key stats for the Flask dashboard cards."""
    hit_rate   = tmdb["success"].mean() * 100
    avg_budget = tmdb["budget"].mean() / 1_000_000
    avg_roi    = tmdb["roi"].mean()
    pos_rate   = imdb["sentiment"].mean() * 100
    top_genre  = tmdb.groupby("genre")["success"].mean().idxmax()

    return {
        "total_movies":    int(len(tmdb)),
        "total_reviews":   int(len(imdb)),
        "hit_rate_pct":    round(hit_rate, 1),
        "avg_budget_m":    round(avg_budget, 1),
        "avg_roi":         round(avg_roi, 2),
        "positive_reviews_pct": round(pos_rate, 1),
        "top_genre":       top_genre,
    }


# ── 3. Chart helpers ─────────────────────────────────────────────────────────
def _save(fig, name: str, out_dir: str):
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", dpi=120, facecolor=BG_COLOR)
    plt.close(fig)
    return path


def chart_genre_success(tmdb: pd.DataFrame, out_dir: str) -> str:
    """Bar chart – Hit rate by genre."""
    _apply_dark_theme()
    data = (tmdb.groupby("genre")["success"]
                .mean()
                .sort_values(ascending=False) * 100)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(data.index, data.values,
                  color=PALETTE[:len(data)], edgecolor="none", zorder=3)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.set_title("🎬  Hit Rate by Genre", fontsize=15, pad=12)
    ax.set_xlabel("Genre"); ax.set_ylabel("Hit Rate (%)")
    ax.grid(axis="y", zorder=0)
    for bar, val in zip(bars, data.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
                color=TEXT_COLOR)
    plt.xticks(rotation=30, ha="right")
    return _save(fig, "genre_success.png", out_dir)


def chart_budget_revenue(tmdb: pd.DataFrame, out_dir: str) -> str:
    """Scatter – Budget vs Revenue coloured by success."""
    _apply_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = tmdb["success"].map({1: "#E50914", 0: "#4A90E2"})
    ax.scatter(tmdb["log_budget"], tmdb["log_revenue"],
               c=colors, alpha=0.35, s=18, edgecolors="none")
    ax.set_title("💰  Budget vs Revenue (log scale)", fontsize=15, pad=12)
    ax.set_xlabel("Log Budget"); ax.set_ylabel("Log Revenue")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E50914",
               markersize=8, label="Hit"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4A90E2",
               markersize=8, label="Flop"),
    ]
    ax.legend(handles=legend_elements, facecolor="#1A1A1A", edgecolor="#333")
    return _save(fig, "budget_revenue.png", out_dir)


def chart_yearly_trend(tmdb: pd.DataFrame, out_dir: str) -> str:
    """Line chart – Number of hits per year."""
    _apply_dark_theme()
    trend = (tmdb.groupby("release_year")["success"]
                 .agg(["sum", "count"])
                 .rename(columns={"sum": "hits", "count": "total"}))
    trend["hit_rate"] = trend["hits"] / trend["total"] * 100

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(trend.index, trend["hit_rate"],
                    alpha=0.2, color="#E50914")
    ax.plot(trend.index, trend["hit_rate"],
            color="#E50914", linewidth=2.5, marker="o", markersize=4)
    ax.set_title("📈  Hit Rate Trend by Year", fontsize=15, pad=12)
    ax.set_xlabel("Release Year"); ax.set_ylabel("Hit Rate (%)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.grid(axis="y")
    return _save(fig, "yearly_trend.png", out_dir)


def chart_runtime_dist(tmdb: pd.DataFrame, out_dir: str) -> str:
    """KDE + histogram for runtime distribution by success."""
    _apply_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 4))
    for label, color in [(1, "#E50914"), (0, "#4A90E2")]:
        subset = tmdb[tmdb["success"] == label]["runtime"]
        ax.hist(subset, bins=30, density=True, alpha=0.4,
                color=color, label="Hit" if label == 1 else "Flop",
                edgecolor="none")
        subset.plot.kde(ax=ax, color=color, linewidth=2.5)
    ax.set_title("⏱  Runtime Distribution: Hits vs Flops", fontsize=15, pad=12)
    ax.set_xlabel("Runtime (minutes)"); ax.set_ylabel("Density")
    ax.legend(facecolor="#1A1A1A", edgecolor="#333")
    return _save(fig, "runtime_dist.png", out_dir)


def chart_vote_distribution(tmdb: pd.DataFrame, out_dir: str) -> str:
    """Violin chart – Vote average by genre."""
    _apply_dark_theme()
    fig, ax = plt.subplots(figsize=(12, 5))
    genres_sorted = (tmdb.groupby("genre")["vote_average"]
                        .median().sort_values(ascending=False).index.tolist())
    parts = ax.violinplot(
        [tmdb[tmdb["genre"] == g]["vote_average"].values for g in genres_sorted],
        positions=range(len(genres_sorted)),
        showmedians=True, showextrema=False
    )
    for pc, col in zip(parts["bodies"], PALETTE):
        pc.set_facecolor(col); pc.set_alpha(0.7)
    parts["cmedians"].set_color("white"); parts["cmedians"].set_linewidth(2)
    ax.set_xticks(range(len(genres_sorted)))
    ax.set_xticklabels(genres_sorted, rotation=30, ha="right")
    ax.set_title("⭐  Vote Average Distribution by Genre", fontsize=15, pad=12)
    ax.set_ylabel("IMDb Vote Average")
    return _save(fig, "vote_dist.png", out_dir)


def chart_sentiment_pie(imdb: pd.DataFrame, out_dir: str) -> str:
    """Donut chart – Positive vs Negative sentiment."""
    _apply_dark_theme()
    counts = imdb["sentiment"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=["Positive", "Negative"],
        colors=["#E50914", "#4A90E2"],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": BG_COLOR, "linewidth": 3},
        pctdistance=0.75
    )
    for t in texts:    t.set_color(TEXT_COLOR); t.set_fontsize(13)
    for at in autotexts: at.set_color("white"); at.set_fontsize(11)
    ax.set_title("💬  Review Sentiment Split", fontsize=15, pad=12)
    return _save(fig, "sentiment_pie.png", out_dir)


# ── 4. Master runner ─────────────────────────────────────────────────────────
def run_eda(tmdb_raw: pd.DataFrame, imdb_raw: pd.DataFrame,
            img_dir: str = "static/img") -> dict:
    """
    Full EDA pipeline. Returns a dict with:
      - stats: summary stats dict
      - charts: dict of chart filenames
    """
    os.makedirs(img_dir, exist_ok=True)

    tmdb = clean_tmdb(tmdb_raw)
    imdb = clean_imdb(imdb_raw)

    stats  = summary_stats(tmdb, imdb)
    charts = {
        "genre_success":  os.path.basename(chart_genre_success(tmdb, img_dir)),
        "budget_revenue": os.path.basename(chart_budget_revenue(tmdb, img_dir)),
        "yearly_trend":   os.path.basename(chart_yearly_trend(tmdb, img_dir)),
        "runtime_dist":   os.path.basename(chart_runtime_dist(tmdb, img_dir)),
        "vote_dist":      os.path.basename(chart_vote_distribution(tmdb, img_dir)),
        "sentiment_pie":  os.path.basename(chart_sentiment_pie(imdb, img_dir)),
    }

    return {"stats": stats, "charts": charts, "tmdb": tmdb, "imdb": imdb}
