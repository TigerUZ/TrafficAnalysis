import numpy as np
import pandas as pd

from ..parsers.base import Handler
from ..common import EXP_RE


class ExperienceParser(Handler):
    """Parse experience strings like 'Опыт работы X лет Y месяцев' into months."""

    SOURCE_COLUMN = "Experience"
    TARGET_COLUMN = "ExperienceMonths"
    MAX_MONTHS = 600

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.SOURCE_COLUMN not in df.columns:
            return df

        df[self.TARGET_COLUMN] = df[self.SOURCE_COLUMN].apply(self._parse_experience).astype(float)
        df[self.TARGET_COLUMN] = df[self.TARGET_COLUMN].clip(lower=0, upper=self.MAX_MONTHS)
        df[self.TARGET_COLUMN] = df[self.TARGET_COLUMN].fillna(df[self.TARGET_COLUMN].median())
        df = df.drop(columns=[self.SOURCE_COLUMN])
        return df

    def _parse_experience(self, value: object) -> float:
        if not isinstance(value, str):
            return np.nan

        clean = value.replace("\xa0", " ").replace("\u202f", " ")
        matches = EXP_RE.findall(clean)
        if not matches:
            return np.nan

        years, months = matches[0]
        years = int(years)
        months = int(months) if months else 0
        return float(years * 12 + months)
