"""
app.py  –  Flask Web Application
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Movie & OTT Platform Analytics Dashboard

Routes:
  /                  → Landing / Hero page
  /dashboard         → EDA charts + summary stats
  /models            → ML model accuracy reports
  /predict           → Single-movie hit/flop predictor form
  /recommend         → Recommendation engine UI
  /api/predict       → JSON endpoint (POST)
  /api/recommend     → JSON endpoint (GET)
"""

import os
import sys
import json
import numpy as np

# ── Make local packages importable ───────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

# Local modules
from utils.generate_dataset import load_or_generate
from utils.eda               import run_eda
from models.ml_models        import train_all, build_features
from models.recommender      import MovieRecommender
from sklearn.preprocessing   import LabelEncoder

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ── Global state (loaded once at startup) ─────────────────────────────────────
print("=" * 55)
print("  🎬  Movie Analytics  |  Loading pipeline …")
print("=" * 55)

tmdb_raw, imdb_raw   = load_or_generate(data_dir="data")
eda_results          = run_eda(tmdb_raw, imdb_raw, img_dir="static/img")
tmdb_clean           = eda_results["tmdb"]
imdb_clean           = eda_results["imdb"]
EDA_STATS            = eda_results["stats"]
EDA_CHARTS           = eda_results["charts"]

print("[App] Running ML pipeline …")
ML_REPORT = train_all(tmdb_clean)

print("[App] Building recommender …")
recommender = MovieRecommender()
recommender.fit(tmdb_clean)

# Load persisted classifier for predictions
RF_MODEL  = joblib.load("models/saved/random_forest.pkl")
GB_MODEL  = joblib.load("models/saved/gradient_boosting.pkl")
LR_MODEL  = joblib.load("models/saved/linear_regression.pkl")
SCALER    = joblib.load("models/saved/scaler.pkl")

# Rebuild encoders (must match ml_models.py)
le_genre  = LabelEncoder().fit(tmdb_clean["genre"])
le_dir    = LabelEncoder().fit(tmdb_clean["director"])
le_actor  = LabelEncoder().fit(tmdb_clean["lead_actor"])

GENRES    = sorted(tmdb_clean["genre"].unique().tolist())
DIRECTORS = sorted(tmdb_clean["director"].unique().tolist())
ACTORS    = sorted(tmdb_clean["lead_actor"].unique().tolist())

print("[App] ✅  All systems ready  →  http://127.0.0.1:5000\n")


# ── Helper: safe label encode (handles unseen labels) ────────────────────────
def safe_encode(encoder: LabelEncoder, value: str) -> int:
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    return 0   # default to first class


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Hero / landing page."""
    return render_template("index.html", stats=EDA_STATS)


@app.route("/dashboard")
def dashboard():
    """EDA visualisations."""
    return render_template("dashboard.html",
                           stats=EDA_STATS,
                           charts=EDA_CHARTS)


@app.route("/models")
def models_page():
    """ML model accuracy reports."""
    lr  = ML_REPORT["linear_regression"]
    rf  = ML_REPORT["random_forest"]
    gb  = ML_REPORT["gradient_boosting"]
    return render_template("models.html", lr=lr, rf=rf, gb=gb)


@app.route("/predict", methods=["GET"])
def predict_page():
    """Movie hit/flop predictor form."""
    return render_template("predict.html",
                           genres=GENRES,
                           directors=DIRECTORS,
                           actors=ACTORS)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    POST JSON body:
    {
      "budget": 50000000,
      "runtime": 120,
      "vote_average": 7.2,
      "cast_popularity": 65,
      "director_popularity": 72,
      "genre": "Action",
      "director": "Christopher Nolan",
      "lead_actor": "Leonardo DiCaprio",
      "release_year": 2023
    }
    """
    try:
        data = request.get_json(force=True)

        budget    = float(data.get("budget", 50_000_000))
        runtime   = float(data.get("runtime", 110))
        vote_avg  = float(data.get("vote_average", 6.5))
        cast_pop  = float(data.get("cast_popularity", 50))
        dir_pop   = float(data.get("director_popularity", 50))
        genre     = data.get("genre", GENRES[0])
        director  = data.get("director", DIRECTORS[0])
        actor     = data.get("lead_actor", ACTORS[0])
        year      = int(data.get("release_year", 2023))

        log_budget = np.log1p(budget)

        features = np.array([[
            log_budget, runtime, vote_avg,
            cast_pop, dir_pop,
            safe_encode(le_genre, genre),
            safe_encode(le_dir, director),
            safe_encode(le_actor, actor),
            year
        ]])

        # Random Forest prediction
        rf_pred  = int(RF_MODEL.predict(features)[0])
        rf_proba = float(RF_MODEL.predict_proba(features)[0][1])

        # Gradient Boosting prediction
        gb_pred  = int(GB_MODEL.predict(features)[0])
        gb_proba = float(GB_MODEL.predict_proba(features)[0][1])

        # Linear Regression ROI prediction
        features_scaled = SCALER.transform(features)
        lr_roi = float(LR_MODEL.predict(features_scaled)[0])

        # Ensemble vote
        ensemble_proba = (rf_proba + gb_proba) / 2
        ensemble_label = "🎉 HIT" if ensemble_proba >= 0.5 else "💔 FLOP"

        return jsonify({
            "status": "ok",
            "input": data,
            "random_forest": {
                "prediction":   "Hit" if rf_pred == 1 else "Flop",
                "hit_probability": round(rf_proba * 100, 1)
            },
            "gradient_boosting": {
                "prediction":   "Hit" if gb_pred == 1 else "Flop",
                "hit_probability": round(gb_proba * 100, 1)
            },
            "linear_regression": {
                "predicted_roi": round(max(lr_roi, 0), 2)
            },
            "ensemble": {
                "verdict":      ensemble_label,
                "confidence":   round(ensemble_proba * 100, 1)
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/recommend", methods=["GET"])
def recommend_page():
    """Recommendation engine UI."""
    return render_template("recommend.html",
                           genres=recommender.all_genres(),
                           titles=recommender.all_titles()[:200])   # limit dropdown


@app.route("/api/recommend", methods=["GET"])
def api_recommend():
    """
    GET params:
      ?genre=Action&min_rating=6.5&top_n=8
      or
      ?title=Movie_0042&top_n=8
    """
    try:
        genre      = request.args.get("genre", "").strip()
        title      = request.args.get("title", "").strip()
        min_rating = float(request.args.get("min_rating", 6.0))
        top_n      = int(request.args.get("top_n", 8))

        if title:
            results = recommender.recommend(title, top_n=top_n)
            mode    = f"Similar to: {title}"
        elif genre:
            results = recommender.recommend_by_prefs(genre, min_rating, top_n)
            mode    = f"Top {genre} movies (rating ≥ {min_rating})"
        else:
            return jsonify({"status": "error",
                            "message": "Provide genre or title param"}), 400

        return jsonify({
            "status":  "ok",
            "mode":    mode,
            "count":   len(results),
            "results": results
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
