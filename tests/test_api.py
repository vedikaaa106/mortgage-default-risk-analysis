import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_name"] == "Random Forest"


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_prediction():
    borrower = {
        "LOAN": 12000,
        "MORTDUE": 50000,
        "VALUE": 70000,
        "REASON": "HomeImp",
        "JOB": "Other",
        "YOJ": 5,
        "DEROG": 0,
        "DELINQ": 0,
        "CLAGE": 150,
        "NINQ": 1,
        "CLNO": 20,
        "DEBTINC": 30
    }

    response = client.post("/predict", json=borrower)
    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["default_probability"] <= 1
    assert 0 <= result["non_default_probability"] <= 1
    assert abs(
        result["default_probability"]
        + result["non_default_probability"] - 1
    ) < 0.001
    assert result["threshold"] == 0.35


def test_prediction_rejects_extra_fields():
    response = client.post(
        "/predict",
        json={"UNKNOWN_FIELD": 100}
    )
    assert response.status_code == 422
