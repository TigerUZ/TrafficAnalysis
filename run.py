"""Lightweight runner to execute the HW4 parsing pipeline from `src/network_analysis`.

Usage:
    python run_hw4_parsers.py path/to/hh.csv

This script loads the CSV, runs the parser chain and saves `x_data.npy` and
`y_data.npy` next to the input CSV.
"""
import sys
from pathlib import Path
import logging

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_hw4_parsers.py path/to/hh.csv")
        raise SystemExit(2)

    csv_path = Path(sys.argv[1]).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    # Ensure src/ is importable
    repo_root = Path(__file__).resolve().parents[0]
    src_dir = repo_root / "src"
    sys.path.insert(0, str(src_dir))

    from network_analysis.parsers import (
        Chain,
        SexAgeParser,
        SalaryParser,
        CityParser,
        EmploymentParser,
        ScheduleParser,
        EducationParser,
        AutoParser,
        ExperienceParser,
        MissingValuesCleaner,
    )
    from network_analysis.common import COLS_TO_DELETE, COLS_TO_RENAME

    import pandas as pd
    import numpy as np

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    df = pd.read_csv(csv_path)
    df = df.rename(columns=COLS_TO_RENAME)

    chain = Chain()
    chain.add_handler(SexAgeParser())
    chain.add_handler(SalaryParser())
    chain.add_handler(CityParser())
    chain.add_handler(EmploymentParser())
    chain.add_handler(ScheduleParser())
    chain.add_handler(EducationParser())
    chain.add_handler(AutoParser())
    chain.add_handler(ExperienceParser())
    chain.add_handler(MissingValuesCleaner())

    processed = chain.handle(df)
    processed = processed.drop(columns=COLS_TO_DELETE, errors="ignore")

    if "Salary" not in processed.columns:
        raise RuntimeError("Salary column missing after processing")

    y = processed["Salary"].to_numpy()
    X = processed.drop(columns=["Salary"]).to_numpy()

    # Save outputs into src/network_analysis/output/<csv_stem>/
    output_root = src_dir / "network_analysis" / "output"
    output_root.mkdir(parents=True, exist_ok=True)

    run_subdir = output_root / csv_path.stem
    run_subdir.mkdir(parents=True, exist_ok=True)

    x_path = run_subdir / "x_data.npy"
    y_path = run_subdir / "y_data.npy"

    np.save(x_path, X)
    np.save(y_path, y)

    logging.info("Saved: %s", x_path)
    logging.info("Saved: %s", y_path)
    logging.info("X shape: %s, y shape: %s", X.shape, y.shape)
