"""
Скрипт обучения модели прогнозирования дефолта по кредитным картам.

Датасет: Default of Credit Card Clients Dataset (UCI Machine Learning Repository).
Целевая переменная: default.payment.next.month (1 - клиент допустит дефолт
в следующем месяце, 0 - не допустит).

Запуск:
    python models/train_model.py

По завершении в папке models/ появляются файлы:
    - model_v1.pkl      обученная модель (GradientBoostingClassifier)
    - model_v2.pkl      альтернативная версия модели (RandomForestClassifier)
      для последующего A/B-тестирования
    - feature_columns.pkl   список признаков в порядке, ожидаемом моделью
    - metrics.json      метрики качества обеих моделей на отложенной выборке
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "UCI_Credit_Card.csv"
MODELS_DIR = BASE_DIR / "models"

TARGET_COLUMN = "default.payment.next.month"
ID_COLUMN = "ID"
RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    """Загружает исходный csv-файл датасета."""
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Отделяет признаки от целевой переменной и возвращает список признаков."""
    feature_columns = [
        col for col in df.columns if col not in (ID_COLUMN, TARGET_COLUMN)
    ]
    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y, feature_columns


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Считает набор технических метрик модели на тестовой выборке."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main() -> None:
    print(f"Загрузка датасета из {DATA_PATH}")
    df = load_dataset(DATA_PATH)
    print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")

    X, y, feature_columns = prepare_features(df)
    print(f"Количество признаков: {len(feature_columns)}")
    print(f"Доля дефолтов в выборке: {y.mean():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Модель v1 - контрольная версия для боевого использования
    print("\nОбучение модели v1 (GradientBoostingClassifier)")
    model_v1 = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
    )
    model_v1.fit(X_train, y_train)
    metrics_v1 = evaluate(model_v1, X_test, y_test)
    print(f"Метрики модели v1: {metrics_v1}")

    # Модель v2 - альтернативная версия для сравнения в A/B-тесте
    print("\nОбучение модели v2 (RandomForestClassifier)")
    model_v2 = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model_v2.fit(X_train, y_train)
    metrics_v2 = evaluate(model_v2, X_test, y_test)
    print(f"Метрики модели v2: {metrics_v2}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_pickle(model_v1, MODELS_DIR / "model_v1.pkl")
    save_pickle(model_v2, MODELS_DIR / "model_v2.pkl")
    save_pickle(feature_columns, MODELS_DIR / "feature_columns.pkl")

    metrics_report = {
        "model_v1": {
            "algorithm": "GradientBoostingClassifier",
            "metrics": metrics_v1,
        },
        "model_v2": {
            "algorithm": "RandomForestClassifier",
            "metrics": metrics_v2,
        },
        "test_size": len(y_test),
        "train_size": len(y_train),
        "random_state": RANDOM_STATE,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, ensure_ascii=False, indent=2)

    print(f"\nМодели сохранены в {MODELS_DIR}")
    print("Обучение завершено")


if __name__ == "__main__":
    main()
