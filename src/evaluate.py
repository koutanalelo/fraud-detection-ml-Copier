import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"


def load_resources():
    """Charger le modèle, ses métadonnées et les données de test."""

    model = joblib.load(
        MODELS_DIR / "fraud_pipeline.joblib"
    )

    with open(
        MODELS_DIR / "metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_test = pd.read_csv(
        DATA_DIR / "y_test.csv"
    ).squeeze("columns")

    return model, metadata, X_test, y_test


def evaluate_model(model, metadata, X_test, y_test):
    """Évaluer les performances du modèle."""

    threshold = metadata["threshold"]

    # Calcul des scores de fraude
    probabilities = model.predict_proba(X_test)[:, 1]

    # Application du seuil sélectionné en validation
    predictions = (probabilities >= threshold).astype(int)

    # Matrice de confusion
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "model": metadata["model_name"],
        "threshold": threshold,
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    }

    print("\nRapport de classification :")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nMatrice de confusion :")

    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ))

    return metrics


def save_metrics(metrics):
    """Enregistrer les résultats de l'évaluation."""

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        DOCS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nPerformances du modèle :")
    print(json.dumps(metrics, indent=4))

    print("\nRésultats sauvegardés dans docs/metrics.json")


if __name__ == "__main__":

    model, metadata, X_test, y_test = load_resources()

    metrics = evaluate_model(
        model,
        metadata,
        X_test,
        y_test
    )

    save_metrics(metrics)