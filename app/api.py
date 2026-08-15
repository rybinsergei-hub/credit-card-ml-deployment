"""
Веб-сервис прогнозирования дефолта по кредитным картам.

Эндпоинты:
    POST /predict   принимает JSON с признаками клиента, возвращает прогноз
                     и вероятность дефолта. Версия модели выбирается через
                     параметр запроса ?model_version=v1|v2 (по умолчанию v1),
                     что используется для A/B-тестирования.
    GET  /health     проверка работоспособности сервиса.

Формат запроса к /predict:
    {
        "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
        "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
        "BILL_AMT5": 0, "BILL_AMT6": 0,
        "PAY_AMT1": 0, "PAY_AMT2": 689, "PAY_AMT3": 0, "PAY_AMT4": 0,
        "PAY_AMT5": 0, "PAY_AMT6": 0
    }

Формат ответа:
    {
        "prediction": 1,
        "probability": 0.7421,
        "model_version": "v1"
    }
"""

import json
import logging
import time
from pathlib import Path

from flask import Flask, g, jsonify, request

from app.model_handler import InvalidFeaturesError, ModelNotFoundError, registry

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Запросы и ответы API логируются в формате JSON построчно (JSON Lines) в файл
# logs/requests.log. В production-среде этот файл может собираться и
# индексироваться, например, стеком ELK (Elasticsearch, Logstash, Kibana)
# или аналогичным решением (Loki + Grafana) для последующего мониторинга.
logger = logging.getLogger("credit_ml_service")
logger.setLevel(logging.INFO)
file_handler = logging.FileHandler(LOG_DIR / "requests.log", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(file_handler)

app = Flask(__name__)


def _log_event(event: dict) -> None:
    logger.info(json.dumps(event, ensure_ascii=False))


@app.before_request
def _start_timer() -> None:
    g.request_started_at = time.time()


@app.route("/predict", methods=["POST"])
def predict():
    """Принимает признаки клиента и возвращает прогноз дефолта."""
    model_version = request.args.get("model_version", default=None)
    payload = request.get_json(silent=True)

    if payload is None:
        error_response = {"error": "Тело запроса должно быть валидным JSON"}
        _log_event(
            {
                "endpoint": "/predict",
                "status": "error",
                "reason": "invalid_json",
                "duration_ms": round((time.time() - g.request_started_at) * 1000, 2),
            }
        )
        return jsonify(error_response), 400

    try:
        result = registry.predict(payload, version=model_version)
    except ModelNotFoundError as exc:
        _log_event(
            {
                "endpoint": "/predict",
                "status": "error",
                "reason": "model_not_found",
                "requested_version": model_version,
                "duration_ms": round((time.time() - g.request_started_at) * 1000, 2),
            }
        )
        return jsonify({"error": str(exc)}), 404
    except InvalidFeaturesError as exc:
        _log_event(
            {
                "endpoint": "/predict",
                "status": "error",
                "reason": "invalid_features",
                "duration_ms": round((time.time() - g.request_started_at) * 1000, 2),
            }
        )
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # неожиданная ошибка инференса
        _log_event(
            {
                "endpoint": "/predict",
                "status": "error",
                "reason": "internal_error",
                "message": str(exc),
                "duration_ms": round((time.time() - g.request_started_at) * 1000, 2),
            }
        )
        return jsonify({"error": "Внутренняя ошибка сервиса при инференсе"}), 500

    _log_event(
        {
            "endpoint": "/predict",
            "status": "ok",
            "model_version": result["model_version"],
            "prediction": result["prediction"],
            "probability": result["probability"],
            "duration_ms": round((time.time() - g.request_started_at) * 1000, 2),
        }
    )
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    """Проверка работоспособности сервиса."""
    return jsonify({"status": "healthy", "available_models": list(registry.models.keys())}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
