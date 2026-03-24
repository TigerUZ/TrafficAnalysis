import argparse
import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config

"""
Predict using a trained regression model and optionally compute metrics.
Saves predictions to the configured output directory.
"""
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prediction using trained regression model"
    )
    parser.add_argument(
        "x_data_path",
        type=Path,
        help="Path to x_data.npy file",
    )
    parser.add_argument(
        "--y-true-path",
        type=Path,
        help="Optional path to y_data.npy for metrics calculation",
    )
    return parser.parse_args()

    """Parse command-line arguments for regression prediction."""
def main() -> None:
    """Main entry point: loads model, predicts, saves output, computes metrics if y_true provided."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    X = np.load(args.x_data_path, allow_pickle=True)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    model = joblib.load(config.MODEL_PATH)
    y_pred = model.predict(X)
    config.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = config.YPRED_OUTPUT_PATH
    np.save(output_path, y_pred)
    logging.info("Predictions saved to %s", output_path)
    if args.y_true_path is None:
        return
    y_true = np.load(args.y_true_path)
    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true.ravel()
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    logging.info("MSE: %.4f", mse)
    logging.info("MAE: %.4f", mae)
    logging.info("R2:  %.4f", r2)

if __name__ == "__main__":
    main()
