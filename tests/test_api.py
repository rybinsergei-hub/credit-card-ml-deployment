"""
Тесты веб-сервиса прогнозирования дефолта.

Запуск:
    pytest tests/test_api.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api import app

SAMPLE_CLIENT = {
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0,
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "healthy"
    assert "v1" in body["available_models"]
    assert "v2" in body["available_models"]


def test_predict_with_valid_payload_returns_prediction(client):
    response = client.post("/predict", json=SAMPLE_CLIENT)
    assert response.status_code == 200

    body = response.get_json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == "v1"


def test_predict_with_model_v2_query_param(client):
    response = client.post("/predict?model_version=v2", json=SAMPLE_CLIENT)
    assert response.status_code == 200

    body = response.get_json()
    assert body["model_version"] == "v2"


def test_predict_with_unknown_model_version_returns_404(client):
    response = client.post("/predict?model_version=v3", json=SAMPLE_CLIENT)
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_predict_with_missing_features_returns_400(client):
    incomplete_payload = {"LIMIT_BAL": 20000, "SEX": 2}
    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_with_invalid_json_returns_400(client):
    response = client.post(
        "/predict", data="это не json", content_type="application/json"
    )
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_with_non_numeric_feature_returns_400(client):
    broken_payload = dict(SAMPLE_CLIENT)
    broken_payload["AGE"] = "двадцать четыре"
    response = client.post("/predict", json=broken_payload)
    assert response.status_code == 400
    assert "error" in response.get_json()
