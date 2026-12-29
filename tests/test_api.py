import sqlite3

import pytest
from conftest import make_transactions
from fastapi.testclient import TestClient

from api.main import create_app
from api.storage import PredictionStore


def make_client(artifacts, tmp_path, **options):
    return TestClient(create_app(
        models_dir=artifacts,
        metrics_path=artifacts / "metrics.json",
        db_path=tmp_path / "predictions.db",
        **options
    ))


@pytest.fixture
def client(artifacts, tmp_path, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    return make_client(artifacts, tmp_path)


def transaction(**changes):
    return {**make_transactions(1).iloc[0].to_dict(), **changes}


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_name"] == "fictif"


@pytest.mark.parametrize("v1, expected", [(8.0, True), (-8.0, False)])
def test_predict(client, v1, expected):
    response = client.post("/predict", json=transaction(V1=v1))

    assert response.status_code == 200
    assert response.json()["is_fraud"] is expected
    assert 0 <= response.json()["fraud_probability"] <= 1


def test_metadata_threshold_is_used(client):
    """Le seuil du modèle (0,8) s'applique, pas 0,5."""

    batch = make_transactions(1000, seed=1).to_dict("records")
    results = client.post(
        "/predict/batch", json={"transactions": batch}
    ).json()["predictions"]

    assert any(0.5 < r["fraud_probability"] < 0.8 for r in results)
    assert all(
        r["is_fraud"] == (r["fraud_probability"] >= 0.8) for r in results
    )


def test_feature_order_does_not_matter(client):
    item = transaction()
    reordered = dict(reversed(item.items()))

    first = client.post("/predict", json=item).json()
    second = client.post("/predict", json=reordered).json()

    assert first["fraud_probability"] == second["fraud_probability"]


@pytest.mark.parametrize("changes", [
    {"Amount": -1},
    {"Time": -1},
    {"V1": "texte"},
    {"V1": None},
    {"Inconnu": 1.0}
])
def test_invalid_transaction_is_rejected(client, changes):
    response = client.post("/predict", json=transaction(**changes))
    assert response.status_code == 422


def test_missing_feature_is_rejected(client):
    item = transaction()
    del item["V14"]
    assert client.post("/predict", json=item).status_code == 422


@pytest.mark.parametrize("size", [0, 1001])
def test_batch_size_is_limited(client, size):
    batch = {"transactions": [transaction()] * size}
    assert client.post("/predict/batch", json=batch).status_code == 422


def test_feedback_feeds_performance(client):
    result = client.post("/predict", json=transaction(V1=8.0)).json()

    response = client.post("/feedback", json={
        "transaction_id": result["transaction_id"], "is_fraud": True
    })
    assert response.status_code == 204

    performance = client.get("/monitoring").json()["performance"]
    assert performance["labelled"] == 1
    assert performance["true_positives"] == 1


def test_feedback_on_unknown_transaction(client):
    response = client.post(
        "/feedback", json={"transaction_id": "absente", "is_fraud": True}
    )
    assert response.status_code == 404


def test_drift_is_detected_and_exposed(client):
    data = make_transactions(1000, seed=2)
    data["V5"] += 3
    client.post(
        "/predict/batch", json={"transactions": data.to_dict("records")}
    )

    drift = client.get("/monitoring").json()["drift"]
    assert drift["status"] == "alert"
    assert list(drift["drifted_features"]) == ["V5"]

    text = client.get("/metrics").text
    assert 'fraud_monitoring_alert{check="drift"} 1.0' in text


def test_metrics_count_predictions(client):
    client.post("/predict", json=transaction(V1=8.0))

    text = client.get("/metrics").text
    assert 'fraud_predictions_total{decision="fraud"} 1.0' in text
    assert 'fraud_predictions_total{decision="legitimate"} 0.0' in text


def test_api_key_is_required(artifacts, tmp_path):
    client = make_client(artifacts, tmp_path, api_key="secret")
    item = transaction()

    assert client.post("/predict", json=item).status_code == 401
    assert client.post(
        "/predict", json=item, headers={"X-API-Key": "faux"}
    ).status_code == 401
    assert client.post(
        "/predict", json=item, headers={"X-API-Key": "secret"}
    ).status_code == 200
    assert client.get("/monitoring").status_code == 401
    assert client.get("/health").status_code == 200


def test_prediction_survives_storage_failure(client, monkeypatch):
    def fail(*args):
        raise sqlite3.OperationalError("disque plein")

    monkeypatch.setattr(PredictionStore, "save", fail)

    assert client.post("/predict", json=transaction()).status_code == 200
    assert "fraud_storage_errors_total 1.0" in client.get("/metrics").text
