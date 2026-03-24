"""
Main data preparation script for developer level classification.
Loads CSV, applies parsing pipeline, and saves features/labels as .npy files.
"""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from network_analysis.classification.parsers.parsers import (
    AutoParser,
    Chain,
    CityParser,
    COLS_TO_DELETE,
    COLS_TO_RENAME,
    DesiredPositionParser,
    EducationParser,
    EmploymentParser,
    ExperienceParser,
    MissingValuesCleaner,
    SalaryParser,
    ScheduleParser,
    SexAgeParser,
)

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for CSV path."""
    parser = argparse.ArgumentParser(
        description="Prepare HH dataset and save x_data.npy / y_data.npy"
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to hh.csv file",
    )
    return parser.parse_args()

def prepare_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load CSV, apply parsing pipeline, and return X, y arrays.
    """
    data = pd.read_csv(csv_path)
    data = data.rename(columns=COLS_TO_RENAME)

    chain = Chain()
    chain.add_handler(SexAgeParser())
    chain.add_handler(SalaryParser())
    chain.add_handler(CityParser())
    chain.add_handler(EmploymentParser())
    chain.add_handler(ScheduleParser())
    chain.add_handler(EducationParser())
    chain.add_handler(AutoParser())
    chain.add_handler(ExperienceParser())
    chain.add_handler(DesiredPositionParser())
    chain.add_handler(MissingValuesCleaner())

    data = chain.handle(data)
    data = data.drop(columns=COLS_TO_DELETE, errors="ignore")

    if "PositionLevel" not in data.columns:
        raise ValueError("Column 'PositionLevel' not found after preprocessing")

    y = data["PositionLevel"].to_numpy()
    X = data.drop(columns=["PositionLevel"]).to_numpy()

    return X, y

def main() -> None:
    """Main entry point: prepares data and saves .npy files."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    csv_path = args.csv_path

    if not csv_path.exists():
        raise FileNotFoundError(f"File not found: {csv_path}")

    X, y = prepare_data(csv_path)

    out_dir = Path(__file__).parent.parent / "output" / "classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_path = out_dir / "x_data.npy"
    y_path = out_dir / "y_data.npy"

    np.save(x_path, X)
    np.save(y_path, y)

    logging.info(f"Saved: {x_path}")
    logging.info(f"Saved: {y_path}")
    logging.info(f"X shape: {X.shape}, y shape: {y.shape}")

if __name__ == "__main__":
    main()
