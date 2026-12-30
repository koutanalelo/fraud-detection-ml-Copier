from pathlib import Path

import mlflow
import pandas as pd


# Configuration

BASE_DIR = Path(__file__).resolve().parents[2]

DOCS_DIR = BASE_DIR / "docs"

TRACKING_URI = "http://127.0.0.1:5000"

EXPERIMENT_NAME = "fraud-detection"


def load_experiments():
    """Récupérer les expérimentations réussies depuis MLflow."""

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise ValueError("Expérience MLflow introuvable.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"]
    )

    return runs


def prepare_results(runs):
    """Nettoyer et préparer les résultats."""

    columns = {
        "run_id": "run_id",
        "tags.mlflow.runName": "run_name",
        "params.model_name": "model",
        "params.configuration": "configuration",
        "params.C": "C",
        "params.n_estimators": "n_estimators",
        "params.max_depth": "max_depth",
        "params.learning_rate": "learning_rate",
        "metrics.validation_accuracy": "accuracy",
        "metrics.validation_precision": "precision",
        "metrics.validation_recall": "recall",
        "metrics.validation_f1": "f1_score",
        "metrics.validation_pr_auc": "pr_auc",
        "metrics.validation_roc_auc": "roc_auc",
        "metrics.threshold": "threshold",
        "metrics.training_time": "training_time"
    }

    results = runs.reindex(
        columns=list(columns.keys())
    ).rename(columns=columns)

    # Exclure les runs incomplets

    results = results.dropna(
        subset=[
            "model",
            "configuration",
            "f1_score",
            "pr_auc",
            "threshold"
        ]
    )

    # Conserver uniquement les modèles étudiés

    results = results[
        results["model"].isin([
            "logistic_regression",
            "random_forest",
            "xgboost"
        ])
    ]

    # Supprimer les doublons en conservant
    # la dernière expérimentation réussie

    results = results.drop_duplicates(
        subset=["model", "configuration"],
        keep="first"
    )

    # Classer les modèles selon leurs performances

    results = results.sort_values(
        by=["f1_score", "pr_auc"],
        ascending=False
    ).reset_index(drop=True)

    return results


def select_best_per_model(results):
    """Sélectionner la meilleure configuration de chaque modèle."""

    best_models = results.drop_duplicates(
        subset=["model"],
        keep="first"
    )

    return best_models.reset_index(drop=True)


def save_results(results, best_models):
    """Exporter les résultats dans des fichiers CSV."""

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        DOCS_DIR / "comparaison_experimentations.csv",
        index=False
    )

    best_models.to_csv(
        DOCS_DIR / "meilleures_configurations.csv",
        index=False
    )

    print("\nRésultats sauvegardés dans docs/")


def main():

    runs = load_experiments()

    print("Nombre de runs réussis :", len(runs))

    results = prepare_results(runs)

    print(
        "Nombre de configurations uniques :",
        len(results)
    )

    if results.empty:
        raise RuntimeError(
            "Aucune expérimentation exploitable."
        )

    display_columns = [
        "model",
        "configuration",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
        "training_time"
    ]

    print("\n" + "=" * 70)
    print("CLASSEMENT GLOBAL DES EXPERIMENTATIONS")
    print("=" * 70)

    print(
        results[display_columns]
        .round(5)
        .to_string(index=False)
    )

    best_models = select_best_per_model(results)

    print("\n" + "=" * 70)
    print("MEILLEURE CONFIGURATION DE CHAQUE MODELE")
    print("=" * 70)

    print(
        best_models[display_columns]
        .round(5)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MEILLEUR MODELE GLOBAL SUR LA VALIDATION")
    print("=" * 70)

    print(results.iloc[0].to_string())

    save_results(results, best_models)

    if len(results) != 10:
        print(
            "\nATTENTION : nous attendions "
            "10 configurations uniques."
        )


if __name__ == "__main__":
    main()