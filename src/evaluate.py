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
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"


MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost"
]


def load_test_data():
    """Charger les données de test."""

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_test = pd.read_csv(
        DATA_DIR / "y_test.csv"
    ).squeeze("columns")

    return X_test, y_test


def evaluate_model(name, X_test, y_test):
    """Évaluer un modèle sur les données de test."""

    model = joblib.load(
        MODELS_DIR / f"{name}.joblib"
    )

    with open(
        MODELS_DIR / f"{name}_metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    threshold = metadata["threshold"]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "threshold": threshold,
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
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


def main():

    X_test, y_test = load_test_data()

    results = []

    for name in MODEL_NAMES:

        print("\nEvaluation du modèle :", name)

        metrics = evaluate_model(
            name,
            X_test,
            y_test
        )

        results.append(metrics)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Création du tableau comparatif
    comparison = pd.DataFrame(results)

    comparison.to_csv(
        DOCS_DIR / "comparaison_modeles.csv",
        index=False
    )

    # Sauvegarde des métriques des trois modèles
    all_metrics = {
        result["model"]: result
        for result in results
    }

    with open(
        DOCS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(all_metrics, file, indent=4)

    # Identifier le modèle sélectionné en validation
    with open(
        MODELS_DIR / "best_model_metadata.json",
        encoding="utf-8"
    ) as file:
        best_model = json.load(file)

    print("\nCOMPARAISON DES TROIS MODELES\n")

    print(comparison.to_string(index=False))

    print("\nModèle sélectionné en validation :")
    print(best_model["model_name"])

    print("\nEvaluation terminée avec succès.")


if __name__ == "__main__":
    main()