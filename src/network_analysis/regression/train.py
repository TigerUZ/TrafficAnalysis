import argparse
import logging
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from . import config

"""
Train a regression model using input features and targets, with cross-validation.
Saves the trained model to the configured output directory.
"""
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train regression model with cross-validation"
    )
    parser.add_argument(
        "x_data_path",
        type=Path,
        help="Path to x_data.npy file",
    )
    parser.add_argument(
        "y_data_path",
        type=Path,
        help="Path to y_data.npy file",
    )
    return parser.parse_args()

    """Parse command-line arguments for training the regression model."""
def load_data(x_path: Path, y_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load feature matrix X and target vector y from .npy files.
    Ensures correct shapes and compatibility.
    """
    X = np.load(x_path, allow_pickle=True)
    y = np.load(y_path, allow_pickle=True)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    elif y.ndim != 1:
        raise ValueError(f"y must be 1D or (n, 1), got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples")
    return X, y

def main() -> None:
    """Main entry point: trains regression model and saves it to disk."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    X, y = load_data(args.x_data_path, args.y_data_path)

    X_train, x_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    x_val, _, y_val, _ = train_test_split(
        x_tmp, y_tmp, test_size=0.5, random_state=42
    )

    model = LinearRegression()
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=kfold, scoring="neg_mean_squared_error"
    )
    logging.info(
        "CV MSE: mean=%.4f, std=%.4f", -cv_scores.mean(), cv_scores.std()
    )

    x_final = np.vstack((X_train, x_val))
    y_final = np.concatenate((y_train, y_val))
    model.fit(x_final, y_final)

    config.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    logging.info("Model saved to %s", config.MODEL_PATH)

if __name__ == "__main__":
    main()
