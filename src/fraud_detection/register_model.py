import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from mlflow import MlflowClient

from fraud_detection.train import get_trusted_types


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
DATA_DIR = BASE_DIR / "data" / "processed"

TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENT_NAME = "fraud-detection-registry"

REGISTERED_MODEL_NAME = "fraud-detection-model"

MODEL_ALIAS = "champion"


# ==================================================
# 2. Lecture des fichiers JSON
# ==================================================

def load_json(path):
    """Charger un fichier JSON."""

    with open(path, encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# 3. Vérification du Quality Gate
# ==================================================

def check_quality_gate():
    """Vérifier que le modèle respecte les critères de qualité."""

    report = load_json(
        DOCS_DIR / "validation_report.json"
    )

    if report["passed"] is not True:

        raise RuntimeError(
            "Quality Gate échoué : enregistrement interdit."
        )

    if not all(
        check["passed"] is True
        for check in report["checks"].values()
    ):
        raise RuntimeError(
            "Un critère de qualité n'est pas respecté."
        )

    print("Quality Gate : VALIDÉ")

    return report


# ==================================================
# 4. Chargement du modèle sélectionné
# ==================================================

def load_best_model():
    """Charger le pipeline sélectionné par DVC."""

    pipeline = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    metadata = load_json(
        MODELS_DIR / "best_model_metadata.json"
    )

    print("Modèle sélectionné :", metadata["model_name"])
    print("Seuil optimal :", metadata["threshold"])

    return pipeline, metadata


# ==================================================
# 5. Chargement des performances
# ==================================================

def load_model_metrics(model_name):
    """Récupérer les métriques du jeu de test."""

    metrics = load_json(
        DOCS_DIR / "metrics.json"
    )

    return metrics[model_name]


# ==================================================
# 6. Chargement des hyperparamètres
# ==================================================

def load_hyperparameters(model_name):
    """Récupérer les hyperparamètres retenus."""

    with open(
        BASE_DIR / "params.yaml",
        encoding="utf-8"
    ) as file:

        params = yaml.safe_load(file)

    return params["models"][model_name]


# ==================================================
# 7. Configuration de MLflow
# ==================================================

def configure_mlflow():

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_registry_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow configuré.")


# ==================================================
# 8. Enregistrement du modèle
# ==================================================

def register_model():

    # Vérifier le Quality Gate

    report = check_quality_gate()

    # Charger le modèle validé

    pipeline, metadata = load_best_model()

    model_name = metadata["model_name"]

    # Vérifier la cohérence des fichiers

    if report["model_name"] != model_name:

        raise RuntimeError(
            "Le modèle sélectionné ne correspond pas "
            "au rapport de validation."
        )

    # Charger les métriques et les hyperparamètres

    metrics = load_model_metrics(model_name)

    hyperparameters = load_hyperparameters(model_name)

    if metrics["threshold"] != metadata["threshold"]:

        raise RuntimeError(
            "Incohérence du seuil de classification."
        )

    for metric_name, check in report["checks"].items():

        if metrics[metric_name] != check["value"]:

            raise RuntimeError(
                f"Incohérence de la métrique {metric_name}."
            )

    # Configurer MLflow

    configure_mlflow()

    # Exemple de données pour le schéma MLflow

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv",
        nrows=5
    )

    with mlflow.start_run(
        run_name=f"{model_name}_validated"
    ) as run:

        # Informations générales

        mlflow.log_param("model_name", model_name)

        mlflow.log_param("quality_gate", "passed")

        mlflow.log_params(hyperparameters)

        # Métriques de validation

        mlflow.log_metrics({
            "validation_f1": metadata["validation_f1"],
            "validation_pr_auc": metadata["validation_pr_auc"],
            "threshold": metadata["threshold"]
        })

        # Métriques de test

        mlflow.log_metrics({
            "test_accuracy": metrics["accuracy"],
            "test_precision": metrics["precision"],
            "test_recall": metrics["recall"],
            "test_f1": metrics["f1_score"],
            "test_roc_auc": metrics["roc_auc"],
            "test_pr_auc": metrics["pr_auc"],
            "true_positives": metrics["true_positives"],
            "false_positives": metrics["false_positives"],
            "false_negatives": metrics["false_negatives"],
            "true_negatives": metrics["true_negatives"]
        })

        # Enregistrement des métadonnées

        mlflow.log_dict(
            metadata,
            "metadata.json"
        )

        # Enregistrement du rapport Quality Gate

        mlflow.log_dict(
            report,
            "validation_report.json"
        )

        # Enregistrement de la configuration DVC

        mlflow.log_artifact(
            str(BASE_DIR / "params.yaml")
        )

        mlflow.log_artifact(
            str(BASE_DIR / "dvc.lock")
        )

        # Sauvegarde du pipeline complet

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train,
            serialization_format="skops",
            skops_trusted_types=get_trusted_types(
                model_name
            )
        )

        print("Pipeline enregistré dans MLflow.")

        # Création d'une version dans Model Registry

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=REGISTERED_MODEL_NAME
        )

        run_id = run.info.run_id

    # ==================================================
    # 9. Attribution de l'alias champion
    # ==================================================

    client = MlflowClient()

    version = registered_model.version

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="quality_gate",
        value="passed"
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="threshold",
        value=str(metadata["threshold"])
    )

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=version,
        key="validation_run_id",
        value=run_id
    )

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=MODEL_ALIAS,
        version=version
    )

    client.update_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version,
        description=(
            f"Modèle {model_name} validé par le Quality Gate. "
            f"F1-score test : {metrics['f1_score']:.4f}. "
            f"Precision : {metrics['precision']:.4f}. "
            f"Recall : {metrics['recall']:.4f}. "
            f"Seuil : {metadata['threshold']:.6f}."
        )
    )

    # ==================================================
    # 10. Résumé de l'enregistrement
    # ==================================================

    print("\n" + "=" * 60)

    print("MODELE ENREGISTRE AVEC SUCCES")

    print("=" * 60)

    print("Nom :", REGISTERED_MODEL_NAME)

    print("Version :", version)

    print("Algorithme :", model_name)

    print("Alias :", MODEL_ALIAS)

    print("Quality Gate : PASSED")

    print("Precision :", metrics["precision"])

    print("Recall :", metrics["recall"])

    print("F1-score :", metrics["f1_score"])

    print("Seuil :", metadata["threshold"])

    print(
        "URI :",
        f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    )


# ==================================================
# 11. Point d'entrée
# ==================================================

if __name__ == "__main__":

    register_model()