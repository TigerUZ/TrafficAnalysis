import pandas as pd

from ..common import EDU_MAP, EDU_SECONDARY, EDU_SPECIAL, EDU_INCOMPLETE, EDU_VYSHE, EDU_UNKNOWN, EDU_COL
from ..parsers.base import Handler


class EducationParser(Handler):
    """Parse education level and encode as integer according to order."""

    EDUCATION_ORDER = [EDU_SECONDARY, EDU_SPECIAL, EDU_INCOMPLETE, EDU_VYSHE]

    @staticmethod
    def _parse_education(value: str | None) -> str:
        if not isinstance(value, str):
            return EDU_UNKNOWN

        value = value.lower()
        matches = [key for key, keywords in EDU_MAP.items() if any(word in value for word in keywords)]
        return matches[0] if matches else EDU_UNKNOWN

    def handle(self, data: pd.DataFrame) -> pd.DataFrame:
        data[EDU_COL] = data["Образование и ВУЗ"].apply(self._parse_education)
        edu_map = {level: i for i, level in enumerate(self.EDUCATION_ORDER)}
        data[EDU_COL] = data[EDU_COL].map(edu_map).fillna(-1).astype(int)
        return data
