"""Запуск из терминала: python3 -u e003.py"""

from ast import literal_eval
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import pandas as pd
from joblib import Parallel
from tqdm import tqdm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def log(message):
    print(message, flush=True)


@contextmanager
def tree_progress(total):
    with tqdm(total=total, desc="Обучение", unit="дер.", dynamic_ncols=True) as bar:
        def update_progress(parallel):
            bar.update(parallel.n_completed_tasks - bar.n)

        # При обучении леса каждая задача joblib строит одно дерево.
        with patch.object(Parallel, "print_progress", update_progress):
            yield


def parse_review_tags(value):
    return {tag.strip() for tag in literal_eval(value)}


def expand_reviews(frame, numeric_columns, tags, tag_to_id):
    tag_ids = tags.map(lambda values: [tag_to_id.get(tag, 0) for tag in values])
    rows = tag_ids.explode().fillna(0).astype(int)
    features = frame.loc[rows.index, numeric_columns].copy()
    features["tag_id"] = rows
    return features


def main():
    start = monotonic()
    log("E003 · Читаем hotels.csv")
    hotels = pd.read_csv(Path(__file__).with_name("hotels.csv"))
    X = hotels.drop(columns="reviewer_score")
    X_train, X_test, y_train, y_test = train_test_split(
        X, hotels["reviewer_score"], test_size=0.25, random_state=42
    )
    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    log(f"Отзывов: обучение {len(X_train)}, проверка {len(X_test)}")
    log("Разбираем теги и строим словарь по обучающим отзывам")
    train_tags = X_train["tags"].fillna("[]").map(parse_review_tags)
    test_tags = X_test["tags"].fillna("[]").map(parse_review_tags)
    tag_counts = train_tags.explode().value_counts()
    tag_to_id = {tag: i for i, tag in enumerate(tag_counts.index, start=1)}
    log(f"Тегов в словаре: {len(tag_to_id)}. Разворачиваем отзывы")
    train = expand_reviews(X_train, numeric_columns, train_tags, tag_to_id)
    test = expand_reviews(X_test, numeric_columns, test_tags, tag_to_id)
    target = y_train.loc[train.index]
    weights = 1 / train.groupby(level=0)["tag_id"].transform("size")
    del hotels, X, X_train, X_test, train_tags, test_tags
    log(f"Строк после explode: обучение {len(train)}, проверка {len(test)}")
    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric_columns),
            ("tag", OneHotEncoder(handle_unknown="ignore"), ["tag_id"]),
        ],
        sparse_threshold=1.0,
    )
    log("Заполняем пропуски и кодируем категории")
    train_matrix = preprocess.fit_transform(train)
    del train
    forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=8)
    log(f"Обучаем 100 деревьев в 8 потоках. Размер матрицы: {train_matrix.shape}")
    with tree_progress(forest.n_estimators):
        forest.fit(train_matrix, target, sample_weight=weights)
    del train_matrix
    log("Строим прогноз и усредняем по отзывам")
    row_predictions = pd.Series(forest.predict(preprocess.transform(test)), index=test.index)
    predictions = row_predictions.groupby(level=0).mean().loc[y_test.index]
    mape_percent = 100 * mean_absolute_percentage_error(y_test, predictions)
    log(f"MAPE E003: {mape_percent:.4f}%")
    for experiment, baseline in [("E001", 14.1418), ("E002", 14.0198)]:
        log(f"Изменение к {experiment}: {mape_percent - baseline:+.4f} п. п.")
    log(f"Общее время: {(monotonic() - start) / 60:.1f} мин")


if __name__ == "__main__":
    main()
