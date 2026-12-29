"""Construire le profil de référence utilisé par le monitoring."""

import json
from pathlib import Path

import joblib
import pandas as pd

from mlops.monitoring import IGNORED_FEATURES, build_profile


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def main():

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(DATA_DIR / "X_val.csv")

    model = joblib.load(MODELS_DIR / "best_model.joblib")

    with open(
        MODELS_DIR / "best_model_metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    # Scores calculés sur la validation : sur l'entraînement,
    # le modèle serait artificiellement trop sûr de lui.
    scores = model.predict_proba(X_val)[:, 1]

    reference = {
        "model_name": metadata["model_name"],
        "alert_rate": float((scores >= metadata["threshold"]).mean()),
        "features": {
            name: build_profile(X_train[name].to_numpy())
            for name in X_train.columns
            if name not in IGNORED_FEATURES
        },
        "score": build_profile(scores)
    }

    with open(
        MODELS_DIR / "monitoring_reference.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(reference, file, indent=4)

    print("Profil de référence sauvegardé.")


if __name__ == "__main__":
    main()
