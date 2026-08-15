"""
Модуль загрузки и использования обученных моделей.

Отвечает за:
    - загрузку моделей v1 и v2 с диска;
    - приведение входного JSON к формату, ожидаемому моделью;
    - выбор версии модели по параметру запроса (для A/B-тестирования).
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

DEFAULT_VERSION = "v1"


class ModelNotFoundError(Exception):
    """Выбрасывается, если запрошена версия модели, которой нет на диске."""


class InvalidFeaturesError(Exception):
    """Выбрасывается при некорректном наборе входных признаков."""


def _load_pickle(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Файл {path} не найден. Сначала запустите models/train_model.py"
        )
    with open(path, "rb") as f:
        return pickle.load(f)


class ModelRegistry:
    """
    Хранит в памяти загруженные модели и список ожидаемых признаков.
    Загрузка происходит один раз при старте приложения.
    """

    def __init__(self) -> None:
        self.feature_columns: list[str] = _load_pickle(
            MODELS_DIR / "feature_columns.pkl"
        )
        self.models: dict[str, object] = {
            "v1": _load_pickle(MODELS_DIR / "model_v1.pkl"),
            "v2": _load_pickle(MODELS_DIR / "model_v2.pkl"),
        }

    def get_model(self, version: str):
        version = (version or DEFAULT_VERSION).lower()
        if version not in self.models:
            raise ModelNotFoundError(
                f"Модель версии '{version}' не найдена. Доступны: "
                f"{list(self.models.keys())}"
            )
        return version, self.models[version]

    def build_feature_vector(self, payload: dict) -> pd.DataFrame:
        """
        Проверяет, что во входном JSON присутствуют все ожидаемые признаки,
        и упорядочивает их в соответствии с порядком обучения модели.
        """
        missing = [col for col in self.feature_columns if col not in payload]
        if missing:
            raise InvalidFeaturesError(
                f"В запросе отсутствуют обязательные признаки: {missing}"
            )

        try:
            row = [float(payload[col]) for col in self.feature_columns]
        except (TypeError, ValueError) as exc:
            raise InvalidFeaturesError(
                f"Не удалось привести значения признаков к числовому типу: {exc}"
            ) from exc

        return pd.DataFrame([row], columns=self.feature_columns)

    def predict(self, payload: dict, version: str | None = None) -> dict:
        resolved_version, model = self.get_model(version)
        features = self.build_feature_vector(payload)

        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])

        return {
            "prediction": prediction,
            "probability": round(probability, 4),
            "model_version": resolved_version,
        }


# Единственный экземпляр реестра моделей, создаётся один раз при импорте модуля
registry = ModelRegistry()
