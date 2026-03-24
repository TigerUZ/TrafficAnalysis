"""
Configuration for classification output paths and model storage.
"""

from pathlib import Path

OUTPUT_ROOT = Path(__file__).parent.parent / "output" / "classification"
"""Root directory for classification outputs."""

MODEL_PATH = OUTPUT_ROOT / "model.joblib"
"""Path to save/load the trained classification model."""

METRICS_PATH = OUTPUT_ROOT / "metrics.json"
"""Path to save classification metrics."""

YPRED_OUTPUT_PATH = OUTPUT_ROOT / "y_pred.npy"
"""Path to save classification predictions."""
