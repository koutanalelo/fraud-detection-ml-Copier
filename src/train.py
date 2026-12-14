import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def load_data():
    """Charger les données d'entraînement et de validation."""

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(DATA_DIR / "X_val.csv")

    y_train = pd.read_csv(
        DATA_DIR / "y_train.csv"
    ).squeeze("columns")

    y_val = pd.read_csv(
        DATA_DIR / "y_val.csv"
    ).squeeze("columns")

    return X_train, X_val, y_train, y_val


def create_pipeline():
    """Créer le pipeline de standardisation et de classification."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "standardisation",
                StandardScaler(),
                ["Time", "Amount"]
            )
        ],
        remainder="passthrough"
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    return pipeline


def train_model(pipeline, X_train, y_train):
    """Entraîner le pipeline."""

    print("Entraînement du modèle en cours...")

    pipeline.fit(X_train, y_train)

    print("Entraînement terminé.")

    return pipeline


def find_best_threshold(pipeline, X_val, y_val):
    """Rechercher le seuil maximisant le F1-score."""

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(
        y_val,
        probabilities
    )

    f1_scores = (
        2 * precisions[:-1] * recalls[:-1]
        / (precisions[:-1] + recalls[:-1] + 1e-10)
    )

    best_index = int(np.argmax(f1_scores))

    best_threshold = float(thresholds[best_index])
    best_f1 = float(f1_scores[best_index])

    print("Meilleur seuil :", best_threshold)
    print("F1-score de validation :", best_f1)

    return best_threshold, best_f1


def save_model(pipeline, threshold, best_f1, features):
    """Sauvegarder le pipeline et ses métadonnées."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        MODELS_DIR / "fraud_pipeline.joblib"
    )

    metadata = {
        "model_name": "LogisticRegression",
        "model_version": "1.0",
        "threshold": threshold,
        "validation_f1": best_f1,
        "features": list(features)
    }

    with open(
        MODELS_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("Modèle sauvegardé avec succès.")
    print("Métadonnées sauvegardées avec succès.")


if __name__ == "__main__":

    X_train, X_val, y_train, y_val = load_data()

    pipeline = create_pipeline()

    pipeline = train_model(
        pipeline,
        X_train,
        y_train
    )

    threshold, best_f1 = find_best_threshold(
        pipeline,
        X_val,
        y_val
    )

    save_model(
        pipeline,
        threshold,
        best_f1,
        X_train.columns
    )