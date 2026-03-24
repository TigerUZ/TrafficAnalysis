"""
Plotting utilities for developer level classification.
Generates and saves class distribution plots from label arrays.
"""

import os
from typing import Iterable, Optional, Dict

import numpy as np
import matplotlib.pyplot as plt

import logging

from ..config import OUTPUT_ROOT

POSITION_LEVEL_COUNTS_NAME = 'position_level_counts.png'
POSITION_LEVEL_SHARE_NAME = 'position_level_share.png'

class Plotter:
    """Class for plotting and saving class distribution charts."""
    LABELS = {0: "junior", 1: "middle", 2: "senior"}

    def __init__(self, y: Iterable[int]) -> None:
        self.y = np.asarray(list(y))

    @classmethod
    def from_npy(cls, path: str) -> "Plotter":
        """Load labels from .npy file and create Plotter."""
        y = np.load(path)
        return cls(y)

    def counts(self) -> list[int]:
        """Return class counts in order 0, 1, 2."""
        unique, counts = np.unique(self.y, return_counts=True)
        counts_map = {int(k): int(v) for k, v in zip(unique, counts)}
        return [counts_map.get(k, 0) for k in sorted(self.LABELS.keys())]

    def plot_bar(self, ax=None, title: Optional[str] = None):
        """Plot bar chart of class distribution."""
        counts = self.counts()
        labels = [self.LABELS[k] for k in sorted(self.LABELS.keys())]
        total = sum(counts)
        pct = [100.0 * c / total if total > 0 else 0 for c in counts]
        created_ax = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))
            created_ax = True
        bars = ax.bar(labels, counts, color=["#6baed6", "#74c476", "#fdae6b"])
        ax.set_ylabel("Count")
        ax.set_title(title or "Position level distribution")
        for bar, c, p in zip(bars, counts, pct):
            ax.annotate(f"{c}\n({p:.1f}%)",
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9)
        if created_ax:
            plt.tight_layout()
            return fig
        return ax

    def plot_pie(self, ax=None, title: Optional[str] = None):
        """Plot pie chart of class distribution."""
        counts = self.counts()
        labels = [self.LABELS[k] for k in sorted(self.LABELS.keys())]
        created_ax = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))
            created_ax = True
        ax.pie(
            counts,
            labels=labels,
            autopct="%1.1f%%",
            colors=["#6baed6", "#74c476", "#fdae6b"],
            startangle=90,
        )
        ax.set_title(title or "Position level share")
        if created_ax:
            plt.tight_layout()
            return fig
        return ax

    def save_all(self, out_dir: str = None) -> Dict[str, str]:
        """Save all plots to output directory."""
        if out_dir is None:
            out_dir = OUTPUT_ROOT
        os.makedirs(out_dir, exist_ok=True)
        bar_fig = self.plot_bar()
        bar_path = os.path.join(out_dir, POSITION_LEVEL_COUNTS_NAME)
        bar_fig.savefig(bar_path, dpi=150)
        plt.close(bar_fig)
        pie_fig = self.plot_pie()
        pie_path = os.path.join(out_dir, POSITION_LEVEL_SHARE_NAME)
        pie_fig.savefig(pie_path, dpi=150)
        plt.close(pie_fig)
        return {"bar": bar_path, "pie": pie_path}

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    y_path = str(OUTPUT_ROOT / "y_data.npy")
    if not os.path.exists(y_path):
        logging.info(f"File not found: {y_path}. Run prepare.py first.")
    else:
        p = Plotter.from_npy(y_path)
        out = p.save_all()
        logging.info("Saved:")
        for k, v in out.items():
            logging.info(f" - {k}: {v}")
