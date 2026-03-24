from typing import List

import pandas as pd

from ..parsers.base import Handler


class SexAgeParser(Handler):
    """Parse 'Пол, возраст' column into `Sex` and `Age` and one-hot encode sex."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        split_cols = data["Пол, возраст"].str.split(",", expand=True)
        data[["Sex", "Age"]] = split_cols.iloc[:, :2]

        data["Sex"] = (
            data["Sex"].str.strip().replace({"Мужчина": "Male", "Женщина": "Female"})
        )

        sex_dummies = pd.get_dummies(data["Sex"], prefix="Sex")
        data = pd.concat([data, sex_dummies], axis=1)

        age_split = data["Age"].str.split()
        data["Age"] = pd.to_numeric(age_split.str[0], errors="coerce").astype("Int64")

        return data
