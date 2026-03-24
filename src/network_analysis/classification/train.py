"""
Train a classifier for developer level prediction.
Loads features/labels, trains pipeline, saves model and metrics.
"""

import json
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

from .config import MODEL_PATH, METRICS_PATH, OUTPUT_ROOT

def load_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load features and labels from .npy files."""
    x_path = OUTPUT_ROOT / "x_data.npy"
    y_path = OUTPUT_ROOT / "y_data.npy"
    X = np.load(x_path, allow_pickle=True)
    y = np.load(y_path, allow_pickle=True)
    return X, y

def train_and_save(X: np.ndarray, y: np.ndarray, out_model: Path = MODEL_PATH) -> tuple[dict, np.ndarray]:
    """Train classifier pipeline and save model to out_model."""
    strat = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=1,
            max_features="sqrt",
        )),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    joblib.dump(pipeline, out_model)
    return report, y_test

def main() -> None:
    """Main entry point: trains classifier and saves model/metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    X, y = load_data()
    report, y_test = train_and_save(X, y)
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    logging.info(f"Training finished. Model saved to: {MODEL_PATH}")
    logging.info(f"Metrics saved to: {METRICS_PATH}")

if __name__ == "__main__":
    main()
