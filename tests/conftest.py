import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parents[1]

# Les scripts de src/ s'importent comme dans le pipeline DVC
sys.path[:0] = [str(BASE_DIR), str(BASE_DIR / "src")]

from mlops.monitoring import build_profile  # noqa: E402


FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def make_transactions(count, seed=0):
    """Générer des transactions fictives (V1 élevé = fraude)."""

    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        rng.normal(size=(count, len(FEATURES))), columns=FEATURES
    )
    data[["Time", "Amount"]] = data[["Time", "Amount"]].abs()

    return data


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    """Petit modèle fictif : tester l'API sans le dataset réel."""

    folder = tmp_path_factory.mktemp("models")
    data = make_transactions(5000)
    target = (data["V1"] > 1.5).astype(int)

    model = LogisticRegression(max_iter=1000).fit(data, target)
    scores = model.predict_proba(data)[:, 1]
    joblib.dump(model, folder / "best_model.joblib")

    contents = {
        "best_model_metadata.json": {
            "model_name": "fictif",
            "model_version": "1.0",
            "threshold": 0.8,
            "features": FEATURES
        },
        "monitoring_reference.json": {
            "features": {
                name: build_profile(data[name].to_numpy())
                for name in FEATURES
                if name != "Time"
            },
            "score": build_profile(scores)
        },
        "metrics.json": {"fictif": {"precision": 0.9, "recall": 0.9}}
    }

    for name, content in contents.items():
        (folder / name).write_text(json.dumps(content), encoding="utf-8")

    return folder
