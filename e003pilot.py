"""Сравнение E002 и E003 на 20% обучающих отзывов. Запуск: python3 -u e003pilot.py."""

from datetime import datetime
from pathlib import Path
from time import monotonic

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from e003 import expand_reviews, log, parse_review_tags, tree_progress


PROJECT = Path(__file__).resolve().parent
NUMERIC = [
    "additional_number_of_scoring", "average_score",
    "review_total_negative_word_counts", "total_number_of_reviews",
    "review_total_positive_word_counts", "total_number_of_reviews_reviewer_has_given",
    "lat", "lng",
]


def fit_forest(features, target, weights=None):
    forest = RandomForestRegressor(n_estimators=10, n_jobs=2, random_state=42)
    start = monotonic()
    with tree_progress(forest.n_estimators):
        forest.fit(features, target, sample_weight=weights)
    return forest, monotonic() - start


def leisure_features(frame):
    return frame[NUMERIC].assign(
        leisure_trip=frame["tags"].map(lambda tags: int("Leisure trip" in tags))
    )


def run_e002(train, test):
    log("E002 · Числовые признаки и Leisure trip")
    imputer = SimpleImputer(strategy="median")
    features = imputer.fit_transform(leisure_features(train))
    forest, seconds = fit_forest(features, train["reviewer_score"])
    predictions = forest.predict(imputer.transform(leisure_features(test)))
    return 100 * mean_absolute_percentage_error(test["reviewer_score"], predictions), seconds


def run_e003(train, test):
    log("E003 · Формируем словарь и разворачиваем обучающие отзывы")
    counts = train["tags"].explode().value_counts()
    tag_to_id = {tag: i for i, tag in enumerate(counts.index, start=1)}
    rows = expand_reviews(train, NUMERIC, train["tags"], tag_to_id)
    train_rows = len(rows)
    target = train.loc[rows.index, "reviewer_score"]
    weights = 1 / rows.groupby(level=0)["tag_id"].transform("size")
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("tag", OneHotEncoder(handle_unknown="ignore"), ["tag_id"]),
    ], sparse_threshold=1.0)
    matrix = preprocess.fit_transform(rows)
    del rows
    log(f"E003 · Обучающая матрица {matrix.shape}")
    forest, seconds = fit_forest(matrix, target, weights)
    del matrix

    # В каждом пакете целые отзывы, поэтому один отзыв никогда не разделяется.
    log("E003 · Прогноз по полной проверочной выборке")
    predictions = []
    test_rows = 0
    for start in range(0, len(test), 5000):
        batch = test.iloc[start:start + 5000]
        rows = expand_reviews(batch, NUMERIC, batch["tags"], tag_to_id)
        test_rows += len(rows)
        scores = pd.Series(forest.predict(preprocess.transform(rows)), index=rows.index)
        predictions.append(scores.groupby(level=0).mean())
    scores = pd.concat(predictions).loc[test.index]
    mape = 100 * mean_absolute_percentage_error(test["reviewer_score"], scores)
    return mape, seconds, train_rows, test_rows


def main():
    log("Пилот · 10 деревьев, 2 потока, random_state=42")
    hotels = pd.read_csv(PROJECT / "hotels.csv", usecols=[*NUMERIC, "tags", "reviewer_score"])
    train_index, test_index = train_test_split(hotels.index, test_size=0.25, random_state=42)
    train = hotels.loc[train_index].sample(frac=0.20, random_state=42).copy()
    test = hotels.loc[test_index].copy()
    del hotels
    log(f"Исходных отзывов: обучение {len(train)}, проверка {len(test)}")
    for frame in (train, test):
        frame["tags"] = frame["tags"].fillna("[]").map(parse_review_tags)

    baseline, base_seconds = run_e002(train, test)
    log(f"MAPE E002-пилот: {baseline:.4f}%")
    score, seconds, train_rows, test_rows = run_e003(train, test)
    report = (
        f"### Пилот E002 и E003 · {datetime.now():%Y-%m-%d %H:%M}\n\n"
        f"20% обучения, полная проверочная выборка, seed 42, 10 деревьев, 2 потока.\n\n"
        "| Модель | Строк обучения | Строк проверки | Время fit леса, с | MAPE |\n"
        "|---|---:|---:|---:|---:|\n"
        f"| E002-пилот | {len(train)} | {len(test)} | {base_seconds:.1f} | {baseline:.4f}% |\n"
        f"| E003-пилот | {train_rows} | {test_rows} | {seconds:.1f} | {score:.4f}% |\n\n"
        f"Изменение MAPE E003 к E002 по отзывам: {score - baseline:+.4f} п. п."
    )
    log(report)
    with (PROJECT / "experiment_log.md").open("a", encoding="utf-8") as journal:
        journal.write(f"\n{report}\n")


if __name__ == "__main__":
    main()
