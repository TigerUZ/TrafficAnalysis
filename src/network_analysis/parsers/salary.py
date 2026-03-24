import pandas as pd

from ..common import CURRENCIES
from ..parsers.base import Handler


class SalaryParser(Handler):
    """Parse salary column and normalize to base currency using `CURRENCIES`."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        data["Currency"] = data["ЗП"].str.replace(r"\d+", "", regex=True)
        data["Salary"] = data["ЗП"].str.replace(r"\D+", "", regex=True).astype(float)

        data["Currency"] = (
            data["Currency"].str.replace(r"\xa0", "", regex=True).str.replace(" ", "")
        ).replace(
            {
                "бел.руб.": "BYN",
                "руб.": "RUB",
                "грн.": "UAH",
                "сум": "KGS",
                "som": "KGS",
            }
        )

        data["Salary"] *= data["Currency"].map(CURRENCIES)

        q1 = data["Salary"].quantile(0.25)
        q3 = data["Salary"].quantile(0.75)
        iqr = q3 - q1

        return data[(data["Salary"] >= q1 - 1.5 * iqr) & (data["Salary"] <= q3 + 1.5 * iqr)]
