import pandas as pd

from ..parsers.base import Handler


class CityParser(Handler):
    """Normalize city names and one-hot encode top cities."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        split_cols = data["Город"].str.split(",", expand=True)
        data["City"] = split_cols.iloc[:, 0].str.strip()

        data["City"] = data["City"].replace(
            {
                "Saint Petersburg": "SPB",
                "Санкт-Петербург": "SPB",
                "Moscow": "MSK",
                "Москва": "MSK",
            }
        )

        data.loc[~data["City"].isin({"MSK", "SPB"}), "City"] = "Other"

        city_dummies = pd.get_dummies(data["City"], prefix="City")
        return pd.concat([data, city_dummies], axis=1)
