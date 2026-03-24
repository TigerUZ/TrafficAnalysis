from typing import List

import pandas as pd

from .base import Handler


class Chain:
    """Sequential chain of `Handler` instances to process DataFrames."""

    def __init__(self) -> None:
        self.handlers: List[Handler] = []

    def add_handler(self, handler: Handler) -> None:
        self.handlers.append(handler)

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        for handler in self.handlers:
            data = handler.handle(data)
        return data
