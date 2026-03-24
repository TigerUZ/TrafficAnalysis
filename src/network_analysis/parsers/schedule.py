import pandas as pd

from ..common import SCHEDULE_CATEGORIES
from ..parsers.base import Handler


class ScheduleParser(Handler):
    """One-hot encode schedule/work time categories."""

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()

        data["Schedule"] = (
            data["Schedule"].astype(str).str.lower().str.strip().replace(
                {
                    "full day": "полный день",
                    "shift schedule": "сменный график",
                    "flexible schedule": "гибкий график",
                    "rotation based work": "вахтовый метод",
                    "remote working": "удаленная работа",
                }
            )
        )

        data.loc[~data["Schedule"].isin(SCHEDULE_CATEGORIES), "Schedule"] = "unknown"

        for cat in SCHEDULE_CATEGORIES:
            col = f"schedule_{cat.replace(' ', '_')}"
            data[col] = (data["Schedule"] == cat).astype(float)

        return data.drop(columns=["Schedule"])
