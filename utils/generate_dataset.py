"""
utils/generate_dataset.py
━━━━━━━━━━━━━━━━━━━━━━━━━
Generates a realistic synthetic dataset that mimics:
  - IMDb 50K Reviews  (sentiment, rating, review_text)
  - TMDB Movies       (budget, revenue, genre, cast popularity, runtime, etc.)

In production: replace generate_tmdb() / generate_imdb() with actual
Kaggle CSV reads:
    tmdb_df  = pd.read_csv('data/tmdb_5000_movies.csv')
    imdb_df  = pd.read_csv('data/IMDB Dataset.csv')
"""

import numpy as np
import pandas as pd
import random
import os

np.random.seed(42)
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
GENRES = [
    "Action", "Comedy", "Drama", "Thriller", "Horror",
    "Romance", "Sci-Fi", "Animation", "Documentary", "Fantasy"
]

DIRECTORS = [
    "Christopher Nolan", "Steven Spielberg", "Martin Scorsese",
    "Quentin Tarantino", "James Cameron", "Ridley Scott",
    "David Fincher", "Denis Villeneuve", "Jordan Peele", "Greta Gerwig"
]

LEAD_ACTORS = [
    "Leonardo DiCaprio", "Tom Hanks", "Meryl Streep", "Scarlett Johansson",
    "Robert Downey Jr.", "Cate Blanchett", "Denzel Washington",
    "Jennifer Lawrence", "Brad Pitt", "Natalie Portman"
]


# ── TMDB-style Movie Dataset ─────────────────────────────────────────────────
def generate_tmdb(n: int = 5000) -> pd.DataFrame:
    """
    Generates TMDB-style movie metadata.
    Columns mirror those from tmdb_5000_movies.csv on Kaggle.
    """
    years     = np.random.randint(1990, 2024, n)
    budgets   = np.random.lognormal(mean=17, sigma=1.5, size=n).astype(int)
    genres    = np.random.choice(GENRES, n)
    directors = np.random.choice(DIRECTORS, n)
    actors    = np.random.choice(LEAD_ACTORS, n)
    runtimes  = np.random.normal(110, 25, n).clip(60, 210).astype(int)

    # Cast & director popularity (1–100 scale)
    cast_pop  = np.random.beta(2, 5, n) * 100
    dir_pop   = np.random.beta(3, 4, n) * 100

    # Revenue depends on budget + genre + popularity (with noise)
    genre_multiplier = {
        "Action": 2.8, "Animation": 3.1, "Sci-Fi": 2.5,
        "Comedy": 1.8, "Drama": 1.4, "Thriller": 1.6,
        "Horror": 2.2, "Romance": 1.3, "Documentary": 0.8, "Fantasy": 2.4
    }
    mult = np.array([genre_multiplier[g] for g in genres])
    noise = np.random.normal(1, 0.4, n).clip(0.1, 4)
    revenue = (budgets * mult * noise * (1 + cast_pop / 200)).astype(int)

    # IMDb-style vote average (correlated with revenue/budget ratio)
    roi = revenue / (budgets + 1)
    vote_avg = (5.5 + np.log1p(roi) * 0.3 + np.random.normal(0, 0.8, n)).clip(1, 10)

    # Binary success label: revenue > 2× budget AND vote_avg > 6.0
    success = ((revenue > 2 * budgets) & (vote_avg > 6.0)).astype(int)

    df = pd.DataFrame({
        "title":          [f"Movie_{i:04d}" for i in range(n)],
        "release_year":   years,
        "genre":          genres,
        "director":       directors,
        "lead_actor":     actors,
        "budget":         budgets,
        "revenue":        revenue,
        "runtime":        runtimes,
        "vote_average":   vote_avg.round(1),
        "cast_popularity": cast_pop.round(2),
        "director_popularity": dir_pop.round(2),
        "roi":            (revenue / (budgets + 1)).round(3),
        "success":        success         # 1 = Hit, 0 = Flop
    })
    return df


# ── IMDb-style Review Dataset ────────────────────────────────────────────────
POSITIVE_PHRASES = [
    "amazing film", "brilliant acting", "stunning visuals", "masterpiece",
    "loved every minute", "highly recommend", "outstanding performance",
    "incredible story", "emotional rollercoaster", "must watch"
]
NEGATIVE_PHRASES = [
    "terrible plot", "boring movie", "waste of time", "awful acting",
    "disappointed", "not worth it", "confusing storyline", "poorly directed",
    "dull and predictable", "worst movie ever"
]

def _make_review(sentiment: int) -> str:
    phrases = POSITIVE_PHRASES if sentiment == 1 else NEGATIVE_PHRASES
    chosen  = random.sample(phrases, k=random.randint(2, 4))
    return ". ".join(chosen).capitalize() + "."

def generate_imdb(n: int = 5000) -> pd.DataFrame:
    """
    Generates IMDb-style review data.
    Mirrors IMDB Dataset.csv from Kaggle.
    """
    sentiments = np.random.choice([0, 1], n, p=[0.4, 0.6])  # 60 % positive
    ratings    = np.where(
        sentiments == 1,
        np.random.randint(7, 11, n),
        np.random.randint(1, 6,  n)
    )
    reviews = [_make_review(s) for s in sentiments]
    genres  = np.random.choice(GENRES, n)

    df = pd.DataFrame({
        "review":    reviews,
        "sentiment": sentiments,   # 1 = positive, 0 = negative
        "rating":    ratings,
        "genre":     genres
    })
    return df


# ── Entry point ──────────────────────────────────────────────────────────────
def load_or_generate(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (tmdb_df, imdb_df).
    Reads from CSVs if already generated; otherwise creates & saves them.
    """
    tmdb_path = os.path.join(data_dir, "tmdb_movies.csv")
    imdb_path = os.path.join(data_dir, "imdb_reviews.csv")

    if os.path.exists(tmdb_path) and os.path.exists(imdb_path):
        return pd.read_csv(tmdb_path), pd.read_csv(imdb_path)

    os.makedirs(data_dir, exist_ok=True)
    tmdb = generate_tmdb(5000)
    imdb = generate_imdb(5000)
    tmdb.to_csv(tmdb_path, index=False)
    imdb.to_csv(imdb_path, index=False)
    print(f"[DataGen] Saved {len(tmdb)} movies → {tmdb_path}")
    print(f"[DataGen] Saved {len(imdb)} reviews → {imdb_path}")
    return tmdb, imdb


if __name__ == "__main__":
    tmdb, imdb = load_or_generate()
    print(tmdb.head())
    print(imdb.head())
