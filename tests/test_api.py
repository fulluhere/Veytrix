
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, state


# --------------------------------------------------
# Mock model and SHAP explainer
# --------------------------------------------------

class MockModel:

    def __init__(self, probability=0.8):
        self.probability = probability

    def predict_proba(self, data):
        return np.array([[1 - self.probability, self.probability]])


class MockExplainer:

    def shap_values(self, data):
        values = np.zeros((1, 30, 2))

        values[0, 0, 1] = 0.5
        values[0, 1, 1] = -0.3
        values[0, 2, 1] = 0.2
        values[0, 3, 1] = -0.1
        values[0, 4, 1] = 0.05

        return values


@pytest.fixture
def client():

    state.model = MockModel()
    state.metadata = {
        "model": "Random Forest",
        "threshold": 0.2934,
        "features": [
            "Time",
            *[f"V{i}" for i in range(1, 29)],
            "Amount"
        ]
    }
    state.explainer = MockExplainer()

    test_client = TestClient(app)

    yield test_client

    state.model = None
    state.metadata = None
    state.explainer = None

@pytest.fixture
def valid_transaction():

    return {
        "Time": 1000,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 150.0
    }



# --------------------------------------------------
# GET /
# --------------------------------------------------

def test_home_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Veytrix API"
    assert response.json()["docs"] == "/docs"


# --------------------------------------------------
# GET /health
# --------------------------------------------------

def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "Random Forest"
    assert data["n_features"] == 30
    assert data["threshold"] == 0.2934
    assert data["shap_enabled"] is True


# --------------------------------------------------
# POST /predict
# --------------------------------------------------

def test_predict_legitimate_transaction(client, valid_transaction):

    state.model = MockModel(probability=0.10)

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200

    data = response.json()

    assert data["fraud_probability"] == 0.1
    assert data["is_fraud"] is False
    assert data["prediction"] == "LEGITIMATE"


def test_predict_fraud_transaction(client, valid_transaction):

    state.model = MockModel(probability=0.80)

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200

    data = response.json()

    assert data["fraud_probability"] == 0.8
    assert data["is_fraud"] is True
    assert data["prediction"] == "FRAUD"


def test_predict_returns_shap_explanations(client, valid_transaction):

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200

    features = response.json()["top_shap_features"]

    assert len(features) == 5

    time_feature = next(f for f in features if f["feature"] == "Time")
    v1_feature = next(f for f in features if f["feature"] == "V1")

    assert time_feature["shap_value"] == 0.5
    assert time_feature["direction"] == "towards_fraud"

    assert v1_feature["shap_value"] == -0.3
    assert v1_feature["direction"] == "away_from_fraud"

def test_predict_rejects_missing_feature(client, valid_transaction):

    valid_transaction.pop("V1")

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422


def test_predict_rejects_negative_amount(client, valid_transaction):

    valid_transaction["Amount"] = -10

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422


def test_predict_rejects_extra_feature(client, valid_transaction):

    valid_transaction["UnexpectedFeature"] = 123

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422


def test_health_returns_503_when_model_unavailable(client):
    state.model = None

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not loaded"


def test_predict_returns_503_when_model_unavailable(client, valid_transaction):
    state.model = None

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 503
    assert response.json()["detail"] == "Model or SHAP explainer is not loaded"

@pytest.mark.parametrize(
    "probability, expected_prediction",
    [
        (0.2933, "LEGITIMATE"),
        (0.2934, "FRAUD"),
        (0.2935, "FRAUD"),
    ],
)
def test_predict_threshold_boundary(
    client, valid_transaction, probability, expected_prediction
):
    state.model = MockModel(probability=probability)

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200
    assert response.json()["prediction"] == expected_prediction
    assert response.json()["is_fraud"] == (expected_prediction == "FRAUD")

def test_predict_accepts_zero_amount(client, valid_transaction):
    valid_transaction["Amount"] = 0

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200


def test_predict_rejects_invalid_time(client, valid_transaction):
    valid_transaction["Time"] = "invalid"

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422

# --------------------------------------------------
# Invalid floating-point values
# --------------------------------------------------

@pytest.mark.parametrize("invalid_value", [
    "NaN",
    "Infinity",
    "-Infinity"
])
def test_predict_rejects_non_finite_values(
    client, valid_transaction, invalid_value
):
    valid_transaction["V1"] = invalid_value

    response = client.post(
        "/predict",
        json=valid_transaction
    )

    assert response.status_code == 422