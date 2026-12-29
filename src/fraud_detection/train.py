import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
PARAMS_PATH = BASE_DIR / "params.yaml"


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


def load_params():
    """Charger les hyperparamètres depuis params.yaml."""

    with open(PARAMS_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)["models"]


def create_models(y_train, params):
    """Créer les trois modèles de classification."""

    # Calcul du déséquilibre des classes
    ratio = (y_train == 0).sum() / (y_train == 1).sum()

    models = {

        "logistic_regression": LogisticRegression(
            **params["logistic_regression"],
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            **params["random_forest"],
            random_state=42,
            n_jobs=2
        ),

        "xgboost": XGBClassifier(
            **params["xgboost"],
            scale_pos_weight=ratio,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=2
        )
    }

    return models


def create_pipeline(model):
    """Associer le prétraitement au modèle."""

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

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])


def find_best_threshold(pipeline, X_val, y_val):
    """Sélectionner le seuil maximisant le F1-score."""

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

    return (
        float(thresholds[best_index]),
        float(f1_scores[best_index]),
        float(average_precision_score(y_val, probabilities))
    )


def save_model(name, pipeline, metadata):
    """Sauvegarder le modèle et ses métadonnées."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        MODELS_DIR / f"{name}.joblib"
    )

    with open(
        MODELS_DIR / f"{name}_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)


def main():

    X_train, X_val, y_train, y_val = load_data()

    models = create_models(y_train, load_params())

    results = []

    for name, model in models.items():

        print("\n" + "=" * 50)
        print("Entraînement du modèle :", name)
        print("=" * 50)

        pipeline = create_pipeline(model)

        pipeline.fit(X_train, y_train)

        threshold, best_f1, pr_auc = find_best_threshold(
            pipeline,
            X_val,
            y_val
        )

        metadata = {
            "model_name": name,
            "model_version": "1.0",
            "threshold": threshold,
            "validation_f1": best_f1,
            "validation_pr_auc": pr_auc,
            "features": list(X_train.columns)
        }

        save_model(name, pipeline, metadata)

        results.append(metadata)

        print("Meilleur seuil :", threshold)
        print("F1-score validation :", best_f1)
        print("PR-AUC validation :", pr_auc)
        print("Modèle sauvegardé.")

    # Sauvegarder les résultats de validation
    with open(
        MODELS_DIR / "validation_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nTous les modèles ont été entraînés.")


if __name__ == "__main__":
    main()