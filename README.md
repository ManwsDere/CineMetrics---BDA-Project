# 🎬 CineMetrics AI — Movie & OTT Platform Analytics

> **ML-powered movie success predictor, personalized recommendation engine,
> and viewer trend analysis platform.**  
> Built with Python, Flask, Scikit-learn, IMDb & TMDB Datasets.

---

## 📌 Problem Statement

| Problem | Solution |
|---|---|
| Predicting which movies will be hits or flops | ML ensemble classifier (RF + GB) with confidence scoring |
| Users struggle to find relevant content | TF-IDF content-based recommendation engine |
| No data-driven patterns for movie success | EDA pipeline with 6 analytical charts + trend visualisations |

---

## 🗂 Project Structure

```
movie_analytics/
│
├── app.py                    # Flask application (routes, API endpoints)
│
├── data/
│   ├── tmdb_movies.csv       # TMDB-style movie metadata (5,000 movies)
│   └── imdb_reviews.csv      # IMDb-style sentiment reviews (5,000)
│
├── models/
│   ├── ml_models.py          # Linear Regression, Random Forest, Gradient Boosting
│   ├── recommender.py        # TF-IDF content-based recommendation engine
│   └── saved/                # Persisted .pkl model files (auto-generated)
│       ├── random_forest.pkl
│       ├── gradient_boosting.pkl
│       ├── linear_regression.pkl
│       └── scaler.pkl
│
├── utils/
│   ├── generate_dataset.py   # Synthetic data generator (replaces Kaggle CSVs)
│   └── eda.py                # EDA pipeline: cleaning + 6 chart generators
│
├── templates/                # Jinja2 HTML templates
│   ├── base.html             # Navigation, fonts, shared CSS
│   ├── index.html            # Landing page
│   ├── dashboard.html        # EDA charts dashboard
│   ├── models.html           # ML accuracy reports
│   ├── predict.html          # Hit/Flop predictor form
│   └── recommend.html        # Recommendation engine UI
│
├── static/
│   └── img/                  # Auto-generated chart PNGs
│
├── outputs/
│   └── ml_report.json        # Machine-readable model results
│
└── requirements.txt
```

---

## ⚙️ Tech Stack

| Layer | Technology | Justification |
|---|---|---|
| Language | Python 3.11 | Industry standard for ML/Data Science |
| Web Framework | Flask 3.0 | Lightweight, easy to extend, API-friendly |
| Data Processing | Pandas, NumPy | Fast tabular ops, vectorised computation |
| ML Models | Scikit-learn | Production-grade, consistent API across algorithms |
| Visualisation | Matplotlib, Seaborn | Publication-quality plots, dark-theme support |
| Recommender | TF-IDF + Cosine Similarity | Effective for content-based filtering without user history |
| Persistence | Joblib | Efficient sklearn model serialisation |
| IDE | VS Code | IntelliSense, Jupyter extension, Git integration |
| Datasets | IMDb 50K Reviews + TMDB Movies (Kaggle) | Industry-standard benchmarks |

---

## 🤖 Machine Learning Models

### 1. Linear Regression
- **Task:** Predict continuous ROI (Return on Investment)
- **Features:** log_budget, runtime, vote_average, cast_popularity, etc.
- **Metrics:** R² Score, RMSE

### 2. Random Forest Classifier ⭐ Best Model
- **Task:** Binary classification — Hit (1) or Flop (0)
- **Config:** 150 estimators, max_depth=12, 5-fold CV
- **Metrics:** Accuracy, F1-score, ROC AUC, Confusion Matrix, Feature Importance

### 3. Gradient Boosting Classifier
- **Task:** Binary classification — benchmark against Random Forest
- **Config:** 120 estimators, learning_rate=0.08, subsampling=0.8
- **Metrics:** Same as RF — used for model comparison chart

### Features Used
```
log_budget            Production budget (log-scaled)
runtime               Film duration in minutes
vote_average          Expected IMDb audience rating
cast_popularity       Lead cast popularity score (1–100)
director_popularity   Director reputation score (1–100)
genre_enc             Genre (label-encoded)
director_enc          Director (label-encoded)
lead_actor_enc        Lead actor (label-encoded)
release_year          Year of release
```

---

## 🔧 Installation & Setup

### 1. Clone / download the project
```bash
cd movie_analytics
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Use real Kaggle datasets
Download from Kaggle and place in `data/`:
- `tmdb_5000_movies.csv` → rename to `tmdb_movies.csv`
- `IMDB Dataset.csv`     → rename to `imdb_reviews.csv`

Then update column mappings in `utils/generate_dataset.py`.

### 5. Run the application
```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🌐 Application Routes

| Route | Description |
|---|---|
| `/` | Hero landing page with platform overview & KPIs |
| `/dashboard` | 6 EDA charts + summary statistics |
| `/models` | Full ML accuracy reports for all 3 models |
| `/predict` | Interactive Hit/Flop predictor form |
| `/recommend` | Genre-based & title-based recommender |
| `POST /api/predict` | JSON prediction API endpoint |
| `GET /api/recommend` | JSON recommendation API endpoint |

---

## 📊 EDA Pipeline

```
raw data
  → drop_duplicates()
  → fill_na(median)
  → remove outliers (budget/revenue > 10K)
  → add log_budget, log_revenue
  → generate 6 charts:
      1. Genre Hit Rate (bar)
      2. Budget vs Revenue (scatter)
      3. Yearly Trend (line + fill)
      4. Runtime Distribution (KDE + histogram)
      5. Vote Average by Genre (violin)
      6. Review Sentiment (donut)
```

---

## 🎯 Recommendation Engine

```
Algorithm: Content-Based Filtering

Corpus = genre×3 + director×2 + lead_actor + decade
TF-IDF matrix → Cosine Similarity → Similarity Score

Quality Score = 0.6 × norm(vote_average) + 0.4 × norm(roi)
Final Score   = 0.7 × similarity + 0.3 × quality_score
```

---

## 📁 Key Output Files

| File | Description |
|---|---|
| `static/img/*.png` | All 13 charts (EDA + ML) |
| `outputs/ml_report.json` | Full model accuracy report (JSON) |
| `models/saved/*.pkl` | Persisted trained models |

---

## 👨‍💻 Resume-Worthy Highlights

- ✅ End-to-end ML pipeline from data → cleaning → modelling → web deployment
- ✅ Three ML models with comparative evaluation
- ✅ Custom TF-IDF recommendation engine
- ✅ REST API endpoints consumable by any frontend
- ✅ Dark-theme cinematic Flask dashboard
- ✅ Production-ready project structure with separation of concerns
- ✅ Scalable: drop in real Kaggle CSVs with minimal changes

---

*Built as part of Movie & OTT Platform Analytics project using Big Data techniques.*
