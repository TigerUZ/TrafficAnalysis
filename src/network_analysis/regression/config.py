from pathlib import Path

"""
Configuration for regression output paths and model storage.
"""
OUTPUT_ROOT = Path(__file__).parent.parent / "output" / "regression"
"""Root directory for regression outputs."""
MODEL_PATH = OUTPUT_ROOT / "model.joblib"
"""Path to save/load the trained regression model."""
YPRED_OUTPUT_PATH = OUTPUT_ROOT / "y_pred.npy"
"""Path to save regression predictions."""
