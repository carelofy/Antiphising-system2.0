import json
from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database import init_db, register_model
from features import FEATURE_COLUMNS, FEATURE_VERSION

DATASET_PATH = Path("data/phishing_dataset.csv")
MODELS_DIR = Path("models")
MODEL_OUTPUT_PATH = MODELS_DIR / "phishing_pipeline.joblib"
METRICS_OUTPUT_PATH = MODELS_DIR / "evaluation_metrics.json"


def train_and_evaluate() -> None:
    if not DATASET_PATH.exists():
        print(f"Dataset not found at {DATASET_PATH}. Run build_dataset.py first.")
        return

    init_db()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    print(f"Loaded dataset: {len(df)} rows | Features: {len(FEATURE_COLUMNS)}")
    print(f"Class distribution -> Phishing (1): {(y == 1).sum()}, Legitimate (0): {(y == 0).sum()}\n")

    # 80/20 Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Candidate models aligned with Chapter 3
    candidates = {
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", GradientBoostingClassifier(random_state=42)),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
    }

    best_name = None
    best_pipeline = None
    best_f1 = -1.0
    all_metrics = {}

    print("=== Model Evaluation Results (20% Test Set) ===")
    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        all_metrics[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm,
        }

        print(f"\nModel: {name}")
        print(f"  Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  F1-Score : {f1:.4f}")
        print(f"  Confusion Matrix [ [TN, FP], [FN, TP] ]: {cm}")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipeline

    print("\n==============================================")
    print(f"Selected Best Model: {best_name} (F1-Score: {best_f1:.4f})")
    print("==============================================\n")

    # Save trained pipeline and feature metadata
    artefact = {
        "model_name": best_name,
        "model_version": "1.0.0",
        "feature_version": FEATURE_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "pipeline": best_pipeline,
    }
    joblib.dump(artefact, MODEL_OUTPUT_PATH)

    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    # Register model in SQLite model_information table (Table 3.4)
    model_id = register_model(
        model_name=best_name,
        model_version="1.0.0",
        feature_set=f"{FEATURE_VERSION} ({len(FEATURE_COLUMNS)} features)",
        preprocessing_version="imputer_median_v1",
        model_path=str(MODEL_OUTPUT_PATH),
    )

    print(f"Saved model artefact to: {MODEL_OUTPUT_PATH}")
    print(f"Saved evaluation metrics to: {METRICS_OUTPUT_PATH}")
    print(f"Registered in SQLite database with model_id = {model_id}")


if __name__ == "__main__":
    train_and_evaluate()
