import pandas as pd

from ..common import EMPLOYMENT_CATEGORIES, EMPLOYMENT_NORMALIZATION
from ..parsers.base import Handler


class EmploymentParser(Handler):
    """One-hot encode employment types with fixed categories."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()

        data["Employment"] = (
            data["Employment"].astype(str).str.strip().str.lower().replace(EMPLOYMENT_NORMALIZATION)
        )

        data.loc[~data["Employment"].isin(EMPLOYMENT_CATEGORIES), "Employment"] = "unknown"

        for category in EMPLOYMENT_CATEGORIES:
            col_name = f"employment_{category.replace(' ', '_')}"
            data[col_name] = (data["Employment"] == category).astype(float)

        return data.drop(columns=["Employment"])
