"""Contrôle du modèle réel produit par `dvc repro`."""

import pandas as pd
import pytest
from conftest import BASE_DIR
from fastapi.testclient import TestClient

from api.main import create_app


DATA_DIR = BASE_DIR / "data" / "processed"

pytestmark = pytest.mark.skipif(
    not (BASE_DIR / "models" / "monitoring_reference.json").is_file(),
    reason="modèle absent : lancer `dvc repro`"
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("db")
    return TestClient(create_app(db_path=folder / "predictions.db"))


@pytest.fixture(scope="module")
def holdout():
    X = pd.read_csv(DATA_DIR / "X_test.csv")
    y = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")
    return X, y


def predict(client, rows):
    response = client.post(
        "/predict/batch", json={"transactions": rows.to_dict("records")}
    )
    assert response.status_code == 200
    return [item["is_fraud"] for item in response.json()["predictions"]]


def test_api_detects_known_frauds(client, holdout):
    X, y = holdout
    detected = predict(client, X[y == 1])
    assert sum(detected) / len(detected) >= 0.70


def test_api_rarely_flags_legitimate_transactions(client, holdout):
    X, y = holdout
    flagged = predict(client, X[y == 0].head(1000))
    assert sum(flagged) <= 5
