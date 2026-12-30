from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow import MlflowClient


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

TRACKING_URI = "http://127.0.0.1:5000"

REGISTERED_MODEL_NAME = "fraud-detection-model"

MODEL_ALIAS = "champion"


def load_champion():
    """Charger le modèle champion depuis MLflow."""

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_registry_uri(TRACKING_URI)

    client = MlflowClient()

    version = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        MODEL_ALIAS
    )

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}/{version.version}"
    )

    model = mlflow.sklearn.load_model(model_uri)

    threshold = float(version.tags["threshold"])

    print("Modèle :", REGISTERED_MODEL_NAME)
    print("Version :", version.version)
    print("Alias :", MODEL_ALIAS)
    print("Seuil :", threshold)

    return model, threshold


def predict(model, threshold, data):
    """Prédire les transactions frauduleuses."""

    probabilities = model.predict_proba(data)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return pd.DataFrame({
        "probability_fraud": probabilities,
        "prediction": predictions
    })


def main():

    model, threshold = load_champion()

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_test = pd.read_csv(
        DATA_DIR / "y_test.csv"
    ).squeeze("columns")

    # Sélectionner cinq transactions légitimes
    legitimate_indices = y_test[y_test == 0].index[:5]

    # Sélectionner cinq transactions frauduleuses
    fraud_indices = y_test[y_test == 1].index[:5]

    indices = legitimate_indices.append(fraud_indices)

    sample = X_test.loc[indices]

    results = predict(model, threshold, sample)

    results["actual_class"] = y_test.loc[indices].to_numpy()

    results["correct"] = (
        results["prediction"] == results["actual_class"]
    )

    print("\nRESULTATS DES PREDICTIONS\n")

    print(results.to_string(index=False))


if __name__ == "__main__":
    main()