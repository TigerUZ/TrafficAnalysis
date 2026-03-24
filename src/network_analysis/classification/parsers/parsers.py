"""
Parser utilities for developer level classification.
Implements data cleaning, feature extraction, and transformation handlers.
"""

import re
from abc import ABC, abstractmethod
from typing import List

import numpy as np
import pandas as pd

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
	"Обновление резюме"
]

COLS_TO_RENAME: dict[str, str] = {
	"Ищет работу на должность:": "Desired position",
	"Опыт (двойное нажатие для полной версии)": "Experience",
	"Занятость": "Employment",
	"График": "Schedule",
	"Последенее/нынешнее место работы": "Last job",
	"Последеняя/нынешняя должность": "Last position",
}

# Constants to avoid duplicated literals
EDU_VYSHE = "высшее"
EDU_SPECIAL = "среднее специальное"
EDU_INCOMPLETE = "неоконченное высшее"
EDU_SECONDARY = "среднее образование"
EDU_UNKNOWN = "Не указано"
EDU_COL = "Education level"
DESIRED_POS = "Desired position"

CURRENCIES: dict[str, float] = {
	"AZN": 48.8235,
	"BYN": 27.3116,
	"USD": 83.0,
	"EUR": 96.8345,
	"KZT": 0.151579,
	"KGS": 0.949114,
	"UAH": 2.0077,
	"RUB": 1.0,
}

EDU_MAP: dict[str, list[str]] = {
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

POSITION_CATEGORIES = [
	"backend",
	"frontend",
	"data",
	"manager",
	"other",
]


class Handler(ABC):
	"""Базовый интерфейс обработчика данных."""
	@abstractmethod
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		"""Обрабатывает входной DataFrame.
		Аргументы:
			data: Исходный DataFrame
		Вернет: 
			Модифицированный DataFrame
		"""
		raise NotImplementedError()

class SexAgeParser(Handler):
	"""Парсер колонки 'Пол, возраст'."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		split_cols = data["Пол, возраст"].str.split(",", expand=True)
		data[["Sex", "Age"]] = split_cols.iloc[:, :2]
		data["Sex"] = (
			data["Sex"]
			.str.strip()
			.replace({"Мужчина": "Male", "Женщина": "Female"})
		)
		sex_dummies = pd.get_dummies(data["Sex"], prefix="Sex")
		data = pd.concat([data, sex_dummies], axis=1)
		age_split = data["Age"].str.split()
		data["Age"] = pd.to_numeric(
			age_split.str[0],
			errors="coerce"
		).astype("Int64")
		return data

class SalaryParser(Handler):
	"""Парсер зарплаты с приведением к единой валюте."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data["Currency"] = data["ЗП"].str.replace(r"\d+", "", regex=True)
		data["Salary"] = (
			data["ЗП"]
			.str.replace(r"\D+", "", regex=True)
			.astype(float)
		)
		data["Currency"] = (
			data["Currency"]
			.str.replace(r"\xa0", "", regex=True)
			.str.replace(" ", "")
			.replace({
				"бел.руб.": "BYN",
				"руб.": "RUB",
				"грн.": "UAH",
				"сум": "KGS",
				"som": "KGS",
			})
		)
		data["Salary"] *= data["Currency"].map(CURRENCIES)
		q1 = data["Salary"].quantile(0.25)
		q3 = data["Salary"].quantile(0.75)
		iqr = q3 - q1
		return data[
			(data["Salary"] >= q1 - 1.5 * iqr)
			& (data["Salary"] <= q3 + 1.5 * iqr)
		]

class CityParser(Handler):
	"""Парсер городов."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		split_cols = data["Город"].str.split(",", expand=True)
		data["City"] = split_cols.iloc[:, 0].str.strip()
		data["City"] = data["City"].replace({
			"Saint Petersburg": "SPB",
			"Санкт-Петербург": "SPB",
			"Moscow": "MSK",
			"Москва": "MSK",
		})
		data.loc[~data["City"].isin({"MSK", "SPB"}), "City"] = "Other"
		city_dummies = pd.get_dummies(data["City"], prefix="City")
		return pd.concat([data, city_dummies], axis=1)

class EmploymentParser(Handler):
	"""One-hot кодирование типа занятости с фиксированным пространством признаков."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data = data.copy()
		data["Employment"] = (
			data["Employment"]
			.astype(str)
			.str.strip()
			.str.lower()
			.replace(EMPLOYMENT_NORMALIZATION)
		)
		data.loc[
			~data["Employment"].isin(EMPLOYMENT_CATEGORIES),
			"Employment"
		] = "unknown"
		for category in EMPLOYMENT_CATEGORIES:
			col_name = f"employment_{category.replace(' ', '_')}"
			data[col_name] = (data["Employment"] == category).astype(float)
		data = data.drop(columns=["Employment"])
		return data

class ScheduleParser(Handler):
	"""One-hot кодирование рабочего графика с фиксированным пространством признаков."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data = data.copy()
		data["Schedule"] = (
			data["Schedule"]
			.astype(str)
			.str.lower()
			.str.strip()
			.replace({
				"full day": "полный день",
				"shift schedule": "сменный график",
				"flexible schedule": "гибкий график",
				"rotation based work": "вахтовый метод",
				"remote working": "удаленная работа",
			})
		)
		data.loc[
			~data["Schedule"].isin(SCHEDULE_CATEGORIES),
			"Schedule",
		] = "unknown"
		for cat in SCHEDULE_CATEGORIES:
			col = f"schedule_{cat.replace(' ', '_')}"
			data[col] = (data["Schedule"] == cat).astype(float)
		return data.drop(columns=["Schedule"])

class EducationParser(Handler):
	"""Парсер уровня образования."""
	EDUCATION_ORDER = [
		EDU_SECONDARY,
		EDU_SPECIAL,
		EDU_INCOMPLETE,
		EDU_VYSHE,
	]
	@staticmethod
	def _parse_education(value: str | None) -> str:
		if not isinstance(value, str):
			return EDU_UNKNOWN
		value = value.lower()
		matches = [
			key
			for key, keywords in EDU_MAP.items()
			if any(word in value for word in keywords)
		]
		return matches[0] if matches else EDU_UNKNOWN
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data[EDU_COL] = data["Образование и ВУЗ"].apply(self._parse_education)
		edu_map = {level: i for i, level in enumerate(self.EDUCATION_ORDER)}
		data[EDU_COL] = data[EDU_COL].map(edu_map).fillna(-1).astype(int)
		return data

class AutoParser(Handler):
	"""Парсер наличия автомобиля."""
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data["Авто"] = data["Авто"].replace({
			EDU_UNKNOWN: "Unknown",
			"Имеется собственный автомобиль": "HasAuto",
		})
		auto_dummies = pd.get_dummies(data["Авто"], prefix="Auto")
		return pd.concat([data, auto_dummies], axis=1)

class ExperienceParser(Handler):
	"""
	Парсер суммарного опыта работы из HH.
	"""
	SOURCE_COLUMN = "Experience"
	TARGET_COLUMN = "ExperienceMonths"
	MAX_MONTHS = 600
	_EXP_RE = re.compile(
		r"Опыт работы\s+(\d+)\s+лет?"
		r"(?:\s+(\d+)\s+месяц(?:а|ев)?)?",
		re.IGNORECASE,
	)
	def handle(self, df: pd.DataFrame) -> pd.DataFrame:
		if self.SOURCE_COLUMN not in df.columns:
			return df
		df[self.TARGET_COLUMN] = (
			df[self.SOURCE_COLUMN]
			.apply(self._parse_experience)
			.astype(float)
		)
		df[self.TARGET_COLUMN] = df[self.TARGET_COLUMN].clip(lower=0, upper=self.MAX_MONTHS)
		df[self.TARGET_COLUMN] = df[self.TARGET_COLUMN].fillna(df[self.TARGET_COLUMN].median())
		df = df.drop(columns=[self.SOURCE_COLUMN])
		return df
	def _parse_experience(self, value: object) -> float:
		if not isinstance(value, str):
			return np.nan
		clean = (
			value
			.replace("\xa0", " ")
			.replace("\u202f", " ")
		)
		matches = self._EXP_RE.findall(clean)
		if not matches:
			return np.nan
		years, months = matches[0]
		years = int(years)
		months = int(months) if months else 0
		total_months = years * 12 + months
		return float(total_months)

class DesiredPositionParser(Handler):
	"""
	Парсер желаемой должности для выделения IT специалистов.
	"""
	IT_KEYWORDS = {
		"backend": ["backend", "бэкенд", "python", "java", "golang", "go", "rust", ".net", "c#"],
		"frontend": ["frontend", "фронтенд", "react", "vue", "angular", "javascript"],
		"fullstack": ["fullstack", "full-stack", "full stack", "фулстек"],
		"data": ["data science", "data scientist", "machine learning", "ml ", "аналитик данных", "data engineer", "big data"],
		"devops": ["devops", "devops", "infrastructure", "kubernetes", "docker", "aws", "gcp", "azure"],
		"qa": ["qa ", "тестировщик", "test automation", "автоматизация тестов"],
		"security": ["security", "информационная безопасность", "infosec"],
		"admin": ["administrator", "администратор", "sysadmin", "системный администратор"],
	}
	LEVEL_KEYWORDS = {
		"junior": ["junior", "джуниор", "junior ", "jn", "trainee", "стажер"],
		"senior": ["senior", "сениор", "senior ", "sr", "lead", "principal", "архитектор"],
		"middle": ["middle", "миддл", "middle ", "mid", "mdn"],
	}
	def _is_it_position(self, position: str) -> bool:
		if not isinstance(position, str):
			return False
		pos_lower = position.lower()
		pos_lower = pos_lower.replace("ё", "е")
		for category, keywords in self.IT_KEYWORDS.items():
			if any(kw in pos_lower for kw in keywords):
				return True
		return False
	def _extract_level(self, position: str, experience_months: float) -> int:
		if not isinstance(position, str):
			return self._level_from_experience(experience_months)
		pos_lower = position.lower()
		pos_lower = pos_lower.replace("ё", "е")
		if any(kw in pos_lower for kw in self.LEVEL_KEYWORDS["senior"]):
			return 2
		elif any(kw in pos_lower for kw in self.LEVEL_KEYWORDS["middle"]):
			return 1
		elif any(kw in pos_lower for kw in self.LEVEL_KEYWORDS["junior"]):
			return 0
		return self._level_from_experience(experience_months)
	@staticmethod
	def _level_from_experience(months: float) -> int:
		if pd.isna(months):
			return 1
		months = float(months)
		if months < 36:
			return 0
		if months < 120:
			return 1
		return 2
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		data = data.copy()
		if "Desired position" not in data.columns:
			return data
		it_mask = data["Desired position"].apply(self._is_it_position)
		data = data[it_mask].reset_index(drop=True)
		data["PositionLevel"] = 0
		for idx, row in data.iterrows():
			experience = row.get("ExperienceMonths", np.nan) if "ExperienceMonths" in data.columns else np.nan
			data.loc[idx, "PositionLevel"] = self._extract_level(row["Desired position"], experience)
		data = data.drop(columns=["Desired position"])
		return data

class MissingValuesCleaner(Handler):
	"""
	Очистка пропусков в данных после полного парсинга.
	"""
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

class Chain:
	"""Цепочка обработчиков DataFrame."""
	def __init__(self) -> None:
		self.handlers: List[Handler] = []
	def add_handler(self, handler: Handler) -> None:
		self.handlers.append(handler)
	def handle(self, data: pd.DataFrame) -> pd.DataFrame:
		for handler in self.handlers:
			data = handler.handle(data)
		return data
