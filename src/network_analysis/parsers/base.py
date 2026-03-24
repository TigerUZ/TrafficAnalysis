from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class Handler(ABC):
    """Base handler interface for DataFrame processing."""

    @abstractmethod
    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process input DataFrame and return modified DataFrame."""
        raise NotImplementedError()
