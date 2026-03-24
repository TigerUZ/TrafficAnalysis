import pandas as pd

from ..parsers.base import Handler
from ..common import EDU_UNKNOWN


class AutoParser(Handler):
    """Parse automobile availability and one-hot encode."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        data["Авто"] = data["Авто"].replace({EDU_UNKNOWN: "Unknown", "Имеется собственный автомобиль": "HasAuto"})
        auto_dummies = pd.get_dummies(data["Авто"], prefix="Auto")
        return pd.concat([data, auto_dummies], axis=1)
