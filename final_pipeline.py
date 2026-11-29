"""Standalone feature preparation, evaluation, and model persistence.

Run from the project directory with: python3 -u final_pipeline.py
"""

from __future__ import annotations

import re
from ast import literal_eval
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "hotels.csv"
DATASET_FILE = PROJECT_DIR / "hotels_features.parquet"
MODEL_FILE = PROJECT_DIR / "hotel_score_model.joblib"
METADATA_FILE = PROJECT_DIR / "hotel_score_model_metadata.txt"

CITY_ALIASES = {
    "london": "london",
    "paris": "paris",
    "amsterdam": "amsterdam",
    "barcelona": "barcelona",
    "vienna": "vienna",
    "wien": "vienna",
    "milano": "milano",
    "milan": "milano",
}
CITIES = ["london", "paris", "amsterdam", "barcelona", "vienna", "milano"]
BASELINE_E001_MAPE = 14.1418
E005_MAPE = 13.8950


def log(message: str) -> None:
    print(message, flush=True)


def parse_review_tags(value: str | float) -> set[str]:
    if pd.isna(value):
        return set()
    return {tag.strip() for tag in literal_eval(value)}


def extract_nights(tags: set[str]) -> float:
    for tag in tags:
        match = re.fullmatch(r"Stayed (\d+) nights?", tag)
        if match:
            return float(match.group(1))
    return float("nan")


def city_from_hotel_name(name: str | float) -> str:
    if pd.isna(name):
        return "unknown"
    words = re.findall(r"[^\W\d_]+", name.casefold())
    found = {CITY_ALIASES[word] for word in words if word in CITY_ALIASES}
    if len(found) > 1:
        return "ambiguous"
    return next(iter(found), "unknown")


def make_feature_dataset(hotels: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    target = hotels["reviewer_score"].copy()
    numeric_columns = (
        hotels.select_dtypes(include="number")
        .columns.drop("reviewer_score")
        .tolist()
    )
    tags = hotels["tags"].map(parse_review_tags)
    features = hotels[numeric_columns].copy()
    features["leisure_trip"] = tags.map(lambda values: int("Leisure trip" in values))
    features["nights"] = tags.map(extract_nights)
    city = hotels["hotel_name"].map(city_from_hotel_name)
    for city_name in CITIES:
        features[f"city_{city_name}"] = city.eq(city_name).astype("int8")
    return features, target


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Не найден исходный датасет: {INPUT_FILE}")
    log(f"Загружаю {INPUT_FILE.name}")
    hotels = pd.read_csv(INPUT_FILE)
    log(f"Строк: {len(hotels):,}; столбцов: {len(hotels.columns)}")

    log("Формирую числовые, tag- и city-признаки")
    X, y = make_feature_dataset(hotels)
    log(f"Матрица признаков: {X.shape}")
    log(f"Пропусков nights: {X['nights'].isna().sum():,}")
    log(f"Пропусков координат lat/lng: {X[['lat', 'lng']].isna().any(axis=1).sum():,}")

    dataset = X.copy()
    dataset["reviewer_score"] = y
    try:
        dataset.to_parquet(DATASET_FILE, index=False)
    except ImportError as error:
        raise RuntimeError(
            "Для записи Parquet нужен pyarrow. Установите его командой "
            "python3 -m pip install pyarrow, затем повторите запуск."
        ) from error
    log(f"Датасет сохранён: {DATASET_FILE.name}")

    train_ids, test_ids = train_test_split(X.index, test_size=0.25, random_state=42)
    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    y_train, y_test = y.loc[train_ids], y.loc[test_ids]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    )
    log("Обучаю RandomForestRegressor: 100 деревьев")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mape = 100 * mean_absolute_percentage_error(y_test, predictions)
    log(f"Финальная MAPE: {mape:.4f}%")
    log(f"Изменение к E001: {mape - BASELINE_E001_MAPE:+.4f} п. п.")
    log(f"Изменение к E005: {mape - E005_MAPE:+.4f} п. п.")

    joblib.dump(model, MODEL_FILE)
    log(f"Модель сохранена: {MODEL_FILE.name}")
    metadata = (
        "target=reviewer_score\n"
        f"feature_count={X.shape[1]}\n"
        f"train_size={len(train_ids)}\n"
        f"test_size={len(test_ids)}\n"
        "test_fraction=0.25\nrandom_state=42\nn_estimators=100\n"
        f"mape_percent={mape:.8f}\nfeatures={','.join(X.columns)}\n"
    )
    METADATA_FILE.write_text(metadata, encoding="utf-8")
    log(f"Метаданные сохранены: {METADATA_FILE.name}")


if __name__ == "__main__":
    main()
