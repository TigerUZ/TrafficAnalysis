import pandas as pd

from ..parsers.base import Handler


class MissingValuesCleaner(Handler):
    """Fill missing values: median for numeric, mode/0 for binary, drop others."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()

        for col in data.columns:
            series = data[col]

            if pd.api.types.is_bool_dtype(series):
                data[col] = series.fillna(False)

            elif pd.api.types.is_numeric_dtype(series):
                if self._is_binary(series):
                    data[col] = series.fillna(0)
                else:
                    data[col] = series.fillna(series.median())

            elif pd.api.types.is_datetime64_any_dtype(series):
                median_ts = series.dropna().median()
                data[col] = series.fillna(median_ts)

            else:
                data = data.drop(columns=[col])

        return data

    @staticmethod
    def _is_binary(series: pd.Series) -> bool:
        values = set(series.dropna().unique())
        return values.issubset({0, 1})
