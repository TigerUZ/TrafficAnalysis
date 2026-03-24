import re
from typing import List

COLS_TO_DELETE: List[str] = [
    "Unnamed: 0",
    "Пол, возраст",
    "ЗП",
    "Город",
    "Образование и ВУЗ",
    "Авто",
    "Sex",
    "City",
    "Last job",
    "Last position",
    "Currency",
    "Desired position",
    "Обновление резюме",
]

COLS_TO_RENAME = {
    "Ищет работу на должность:": "Desired position",
    "Опыт (двойное нажатие для полной версии)": "Experience",
    "Занятость": "Employment",
    "График": "Schedule",
    "Последенее/нынешнее место работы": "Last job",
    "Последеняя/нынешняя должность": "Last position",
}

CURRENCIES = {
    "AZN": 48.8235,
    "BYN": 27.3116,
    "USD": 83.0,
    "EUR": 96.8345,
    "KZT": 0.151579,
    "KGS": 0.949114,
    "UAH": 2.0077,
    "RUB": 1.0,
}

EDU_VYSHE = "высшее"
EDU_SPECIAL = "среднее специальное"
EDU_INCOMPLETE = "неоконченное высшее"
EDU_SECONDARY = "среднее образование"
EDU_UNKNOWN = "Не указано"
EDU_COL = "Education level"
DESIRED_POS = "Desired position"

EDU_MAP = {
    EDU_VYSHE: [EDU_VYSHE, "higher education"],
    EDU_SPECIAL: [EDU_SPECIAL, "special", "колледж", "college"],
    EDU_INCOMPLETE: [EDU_INCOMPLETE, "incomplete"],
    EDU_SECONDARY: [EDU_SECONDARY, "secondary education"],
}

EMPLOYMENT_CATEGORIES = [
    "полная занятость",
    "частичная занятость",
    "проектная работа",
    "стажировка",
    "волонтерство",
    "unknown",
]

EMPLOYMENT_NORMALIZATION = {
    "full time": "полная занятость",
    "part time": "частичная занятость",
    "project work": "проектная работа",
    "work placement": "стажировка",
    "volunteering": "волонтерство",
}

SCHEDULE_CATEGORIES = [
    "полный день",
    "сменный график",
    "гибкий график",
    "вахтовый метод",
    "удаленная работа",
    "unknown",
]

POSITION_CATEGORIES = ["backend", "frontend", "data", "manager", "other"]

# Regex for experience parsing reused in ExperienceParser
EXP_RE = re.compile(
    r"Опыт работы\s+(\d+)\s+лет?"
    r"(?:\s+(\d+)\s+месяц(?:а|ев)?)?",
    re.IGNORECASE,
)
