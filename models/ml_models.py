"""
models/ml_models.py
━━━━━━━━━━━━━━━━━━━
Three ML models:
  1. Linear Regression      → Predict ROI (continuous)
  2. Random Forest          → Classify Hit / Flop (binary)
  3. Gradient Boosting      → Classify Hit / Flop (binary, benchmark)

Each model is trained, evaluated, and persisted with joblib.
Returns structured report dicts consumed by the Flask dashboard.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.linear_model      import LinearRegression
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics           import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, roc_curve, auc
)

warnings.filterwarnings("ignore")

# ── Colours (match EDA theme) ─────────────────────────────────────────────────
BG     = "#0D0D0D"
PANEL  = "#1A1A1A"
RED    = "#E50914"
BLUE   = "#4A90E2"
GOLD   = "#F5A623"
WHITE  = "#E0E0E0"

MODEL_DIR  = "models/saved"
REPORT_DIR = "outputs"
IMG_DIR    = "static/img"


def _dark():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL,
        "axes.edgecolor": "#333", "axes.labelcolor": WHITE,
        "xtick.color": WHITE, "ytick.color": WHITE,
        "text.color": WHITE, "grid.color": "#2A2A2A",
        "grid.linestyle": "--", "font.family": "DejaVu Sans",
    })


def _save(fig, name):
    os.makedirs(IMG_DIR, exist_ok=True)
    p = os.path.join(IMG_DIR, name)
    fig.savefig(p, bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close(fig)
    return os.path.basename(p)


# ── Feature Engineering ───────────────────────────────────────────────────────
def build_features(tmdb: pd.DataFrame):
    """
    Encodes categoricals, selects feature matrix X and two targets:
      y_class → binary  (success: Hit=1 / Flop=0)
      y_reg   → continuous (roi)
    """
    df = tmdb.copy()

    # Encode genre
    le_genre = LabelEncoder()
    df["genre_enc"] = le_genre.fit_transform(df["genre"])

    # Encode director & lead actor
    le_dir   = LabelEncoder()
    le_actor = LabelEncoder()
    df["director_enc"]   = le_dir.fit_transform(df["director"])
    df["lead_actor_enc"] = le_actor.fit_transform(df["lead_actor"])

    features = [
        "log_budget", "runtime", "vote_average",
        "cast_popularity", "director_popularity",
        "genre_enc", "director_enc", "lead_actor_enc", "release_year"
    ]

    X        = df[features]
    y_class  = df["success"]
    y_reg    = df["roi"].clip(upper=20)   # cap extreme outliers

    return X, y_class, y_reg, features, le_genre


# ── 1. Linear Regression ──────────────────────────────────────────────────────
def train_linear_regression(X_train, X_test, y_train, y_test, scaler):
    """Predicts ROI (continuous). Evaluates with RMSE and R²."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    # Chart: Actual vs Predicted
    _dark()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, preds, alpha=0.3, color=BLUE, s=15, edgecolors="none")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, color=RED, linewidth=2, linestyle="--", label="Perfect fit")
    ax.set_title("📉  Linear Regression: Actual vs Predicted ROI", fontsize=13, pad=10)
    ax.set_xlabel("Actual ROI"); ax.set_ylabel("Predicted ROI")
    ax.legend(facecolor=PANEL, edgecolor="#333")
    ax.grid(True)
    chart = _save(fig, "lr_actual_vs_pred.png")

    return {
        "model": model,
        "name": "Linear Regression",
        "type": "regression",
        "rmse": round(rmse, 4),
        "r2":   round(r2, 4),
        "chart": chart,
    }


# ── 2. Random Forest Classifier ───────────────────────────────────────────────
def train_random_forest(X_train, X_test, y_train, y_test, feature_names):
    """Binary classification: Hit / Flop. Reports accuracy, F1, confusion matrix."""
    model = RandomForestClassifier(
        n_estimators=150, max_depth=12,
        min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    acc    = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds,
                                   target_names=["Flop", "Hit"], output_dict=True)
    cm     = confusion_matrix(y_test, preds)

    # Cross-val
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

    # Chart 1: Confusion Matrix
    _dark()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["Flop", "Hit"],
                yticklabels=["Flop", "Hit"],
                ax=ax, linewidths=0.5, linecolor="#333",
                annot_kws={"size": 14})
    ax.set_title("🌲  Random Forest – Confusion Matrix", fontsize=13, pad=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    chart_cm = _save(fig, "rf_confusion.png")

    # Chart 2: Feature Importance
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    _dark()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [RED if v == imp.max() else BLUE for v in imp.values]
    ax.barh(imp.index, imp.values, color=colors, edgecolor="none")
    ax.set_title("🔍  Feature Importance – Random Forest", fontsize=13, pad=10)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x")
    chart_fi = _save(fig, "rf_feature_importance.png")

    # Chart 3: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    _dark()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=RED, lw=2.5, label=f"ROC AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--", lw=1.5)
    ax.fill_between(fpr, tpr, alpha=0.1, color=RED)
    ax.set_title("🎯  ROC Curve – Random Forest", fontsize=13, pad=10)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor=PANEL, edgecolor="#333")
    chart_roc = _save(fig, "rf_roc.png")

    return {
        "model": model,
        "name": "Random Forest",
        "type": "classification",
        "accuracy":    round(acc * 100, 2),
        "cv_mean":     round(cv_scores.mean() * 100, 2),
        "cv_std":      round(cv_scores.std() * 100, 2),
        "roc_auc":     round(roc_auc, 4),
        "f1_hit":      round(report["Hit"]["f1-score"], 4),
        "f1_flop":     round(report["Flop"]["f1-score"], 4),
        "precision_hit": round(report["Hit"]["precision"], 4),
        "recall_hit":    round(report["Hit"]["recall"], 4),
        "report_dict": report,
        "charts": {
            "confusion_matrix":   chart_cm,
            "feature_importance": chart_fi,
            "roc_curve":          chart_roc,
        }
    }


# ── 3. Gradient Boosting Classifier ──────────────────────────────────────────
def train_gradient_boosting(X_train, X_test, y_train, y_test, feature_names):
    """Benchmark classifier. Compares with RF."""
    model = GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.08,
        max_depth=5, subsample=0.8, random_state=42
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    acc    = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds,
                                   target_names=["Flop", "Hit"], output_dict=True)
    cm     = confusion_matrix(y_test, preds)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc     = auc(fpr, tpr)

    # Chart: Confusion Matrix
    _dark()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=["Flop", "Hit"],
                yticklabels=["Flop", "Hit"],
                ax=ax, linewidths=0.5, linecolor="#333",
                annot_kws={"size": 14})
    ax.set_title("🚀  Gradient Boosting – Confusion Matrix", fontsize=13, pad=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    chart_cm = _save(fig, "gb_confusion.png")

    # Chart: ROC Curve
    _dark()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color=GOLD, lw=2.5, label=f"ROC AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--", lw=1.5)
    ax.fill_between(fpr, tpr, alpha=0.1, color=GOLD)
    ax.set_title("🎯  ROC Curve – Gradient Boosting", fontsize=13, pad=10)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor=PANEL, edgecolor="#333")
    chart_roc = _save(fig, "gb_roc.png")

    # Chart: Model Comparison Bar
    _dark()
    fig, ax = plt.subplots(figsize=(7, 4))
    models_ = ["Random Forest", "Gradient Boosting"]
    # Note: RF accuracy passed via global; approximate here
    accs    = [acc * 100, acc * 100]   # updated in master runner
    ax.bar(models_, accs, color=[RED, GOLD], edgecolor="none", width=0.5)
    ax.set_ylim(0, 100)
    ax.set_title("🏆  Model Accuracy Comparison", fontsize=13, pad=10)
    ax.set_ylabel("Accuracy (%)")
    for i, v in enumerate(accs):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=12, color=WHITE)
    chart_cmp = _save(fig, "model_comparison.png")

    return {
        "model": model,
        "name": "Gradient Boosting",
        "type": "classification",
        "accuracy":    round(acc * 100, 2),
        "cv_mean":     round(cv_scores.mean() * 100, 2),
        "cv_std":      round(cv_scores.std() * 100, 2),
        "roc_auc":     round(roc_auc, 4),
        "f1_hit":      round(report["Hit"]["f1-score"], 4),
        "f1_flop":     round(report["Flop"]["f1-score"], 4),
        "precision_hit": round(report["Hit"]["precision"], 4),
        "recall_hit":    round(report["Hit"]["recall"], 4),
        "report_dict": report,
        "charts": {
            "confusion_matrix": chart_cm,
            "roc_curve":        chart_roc,
            "model_comparison": chart_cmp,
        }
    }


# ── Master Runner ─────────────────────────────────────────────────────────────
def train_all(tmdb: pd.DataFrame) -> dict:
    """
    Full ML pipeline:
      1. Feature engineering
      2. Train / test split (80 / 20)
      3. Train all three models
      4. Save models to disk
      5. Return structured report
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    X, y_class, y_reg, feature_names, le_genre = build_features(tmdb)

    # Split
    X_train, X_test, yc_train, yc_test = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )
    _, _, yr_train, yr_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    # Scale for Linear Regression
    scaler   = StandardScaler()
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    print("[ML] Training Linear Regression …")
    lr_result  = train_linear_regression(Xs_train, Xs_test, yr_train, yr_test, scaler)

    print("[ML] Training Random Forest …")
    rf_result  = train_random_forest(X_train, X_test, yc_train, yc_test, feature_names)

    print("[ML] Training Gradient Boosting …")
    gb_result  = train_gradient_boosting(X_train, X_test, yc_train, yc_test, feature_names)

    # Fix model comparison chart with real RF accuracy
    _dark()
    fig, ax = plt.subplots(figsize=(7, 4))
    model_names = ["Random Forest", "Gradient Boosting"]
    accs        = [rf_result["accuracy"], gb_result["accuracy"]]
    colors      = [RED, GOLD]
    ax.bar(model_names, accs, color=colors, edgecolor="none", width=0.5)
    ax.set_ylim(50, 100)
    ax.set_title("🏆  Model Accuracy Comparison", fontsize=13, pad=10)
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(axis="y")
    for i, v in enumerate(accs):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=12, color=WHITE)
    fig.savefig(os.path.join(IMG_DIR, "model_comparison.png"),
                bbox_inches="tight", dpi=120, facecolor=BG)
    plt.close(fig)

    # Persist models
    joblib.dump(rf_result["model"],  os.path.join(MODEL_DIR, "random_forest.pkl"))
    joblib.dump(gb_result["model"],  os.path.join(MODEL_DIR, "gradient_boosting.pkl"))
    joblib.dump(lr_result["model"],  os.path.join(MODEL_DIR, "linear_regression.pkl"))
    joblib.dump(scaler,              os.path.join(MODEL_DIR, "scaler.pkl"))

    # Strip non-serialisable model objects before returning
    for r in [lr_result, rf_result, gb_result]:
        r.pop("model", None)

    report = {
        "linear_regression":  lr_result,
        "random_forest":      rf_result,
        "gradient_boosting":  gb_result,
        "feature_names":      feature_names,
    }

    # Save JSON report
    with open(os.path.join(REPORT_DIR, "ml_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("[ML] All models trained & saved ✓")
    return report
