"""
models/recommender.py
━━━━━━━━━━━━━━━━━━━━━
Content-Based Recommendation Engine using:
  - TF-IDF on genre + director + lead_actor
  - Cosine similarity matrix
  - Score boosted by vote_average and roi

Returns top-N similar movies for any given movie index.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class MovieRecommender:
    """
    Content-based movie recommender.

    Usage:
        rec = MovieRecommender()
        rec.fit(tmdb_df)
        results = rec.recommend("Movie_0042", top_n=5)
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.sim_matrix: np.ndarray | None = None
        self.df: pd.DataFrame | None = None
        self._title_index: dict = {}

    # ── Build corpus ──────────────────────────────────────────────────────────
    def _build_corpus(self, df: pd.DataFrame) -> list[str]:
        """
        Creates a text 'soup' for each movie combining:
          genre × 3  (weight boost)
          director × 2
          lead_actor
          decade (rounded release year)
        """
        def soup(row):
            decade   = f"decade_{int(row['release_year'] // 10) * 10}"
            genre3   = f"{row['genre']} " * 3
            director = f"{row['director'].replace(' ', '_')} " * 2
            actor    = row["lead_actor"].replace(" ", "_")
            return f"{genre3}{director}{actor} {decade}"
        return df.apply(soup, axis=1).tolist()

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame):
        """Builds TF-IDF matrix and cosine similarity."""
        self.df          = df.reset_index(drop=True).copy()
        corpus           = self._build_corpus(self.df)
        tfidf_matrix     = self.vectorizer.fit_transform(corpus)
        self.sim_matrix  = cosine_similarity(tfidf_matrix)

        # Normalised quality score (vote_average + roi) for re-ranking
        scaler = MinMaxScaler()
        quality = scaler.fit_transform(
            self.df[["vote_average", "roi"]].clip(upper=20)
        )
        self.df["quality_score"] = 0.6 * quality[:, 0] + 0.4 * quality[:, 1]

        # Map title → index
        self._title_index = {t: i for i, t in enumerate(self.df["title"])}
        return self

    # ── Recommend ─────────────────────────────────────────────────────────────
    def recommend(self, title: str, top_n: int = 8) -> list[dict]:
        """
        Returns top_n recommendations for a given movie title.
        Result is a list of dicts with keys:
            title, genre, director, lead_actor,
            vote_average, roi, success, similarity_score, rank
        """
        if self.sim_matrix is None or self.df is None:
            raise RuntimeError("Call fit() before recommend().")

        if title not in self._title_index:
            # Fallback: return top-rated movies overall
            top = (self.df.sort_values("quality_score", ascending=False)
                         .head(top_n + 1))
            return self._format(top)

        idx  = self._title_index[title]
        sims = self.sim_matrix[idx].copy()
        sims[idx] = 0          # exclude the query movie itself

        # Blend similarity with quality score
        blend = 0.7 * sims + 0.3 * self.df["quality_score"].values
        top_indices = np.argsort(blend)[::-1][:top_n]
        results = self.df.iloc[top_indices].copy()
        results["similarity_score"] = sims[top_indices].round(4)
        return self._format(results)

    # ── Recommend by preferences ──────────────────────────────────────────────
    def recommend_by_prefs(self,
                            genre: str,
                            min_rating: float = 6.0,
                            top_n: int = 8) -> list[dict]:
        """
        Preference-based recommendation (used in the UI form).
        Filters by genre, then ranks by quality_score.
        """
        if self.df is None:
            raise RuntimeError("Call fit() before recommend_by_prefs().")

        filtered = self.df[
            (self.df["genre"].str.lower() == genre.lower()) &
            (self.df["vote_average"] >= min_rating)
        ].copy()

        if filtered.empty:
            filtered = self.df[self.df["genre"].str.lower() == genre.lower()].copy()

        top = filtered.sort_values("quality_score", ascending=False).head(top_n)
        top["similarity_score"] = (top["quality_score"]).round(4)
        return self._format(top)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _format(self, df: pd.DataFrame) -> list[dict]:
        records = []
        for rank, (_, row) in enumerate(df.iterrows(), 1):
            records.append({
                "rank":             rank,
                "title":            row["title"],
                "genre":            row["genre"],
                "director":         row["director"],
                "lead_actor":       row["lead_actor"],
                "vote_average":     round(row["vote_average"], 1),
                "roi":              round(row["roi"], 2),
                "success":          "✅ Hit" if row["success"] == 1 else "❌ Flop",
                "release_year":     int(row["release_year"]),
                "similarity_score": round(row.get("similarity_score", row["quality_score"]), 3),
            })
        return records

    def all_titles(self) -> list[str]:
        return list(self._title_index.keys()) if self._title_index else []

    def all_genres(self) -> list[str]:
        if self.df is None:
            return []
        return sorted(self.df["genre"].unique().tolist())
