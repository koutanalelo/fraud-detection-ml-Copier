import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score
)

from xgboost import XGBClassifier


# ==================================================
# 1. Configuration des chemins
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
PARAMS_PATH = BASE_DIR / "params.yaml"


# ==================================================
# 2. Sélection des modèles à expérimenter
# ==================================================

# Pour le moment, entraîner uniquement XGBoost.
# Les expérimentations Logistic Regression et
# Random Forest sont déjà terminées.

EXPERIMENT_MODELS = [
    "xgboost"
]


# ==================================================
# 3. Chargement des données
# ==================================================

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


# ==================================================
# 4. Chargement des hyperparamètres
# ==================================================

def load_params():
    """Charger les hyperparamètres depuis params.yaml."""

    with open(PARAMS_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)["models"]


# ==================================================
# 5. Création des modèles
# ==================================================

def create_models(y_train, params):
    """Créer les trois modèles de classification."""

    # Calcul du ratio pour gérer le déséquilibre
    # entre transactions légitimes et frauduleuses.

    ratio = (y_train == 0).sum() / (y_train == 1).sum()

    return {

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


# ==================================================
# 6. Création du pipeline Machine Learning
# ==================================================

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


# ==================================================
# 7. Recherche du meilleur seuil de classification
# ==================================================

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


# ==================================================
# 8. Sauvegarde des modèles DVC
# ==================================================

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


# ==================================================
# 9. Configuration MLflow
# ==================================================

def configure_mlflow(tracking_uri, experiment_name):
    """Configurer le serveur et l'expérience MLflow."""

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(experiment_name)

    print("Expérience MLflow :", experiment.name)
    print("Identifiant :", experiment.experiment_id)

    return experiment


# ==================================================
# 10. Configurations des expérimentations
# ==================================================

def get_experiment_configs():
    """Définir les configurations des hyperparamètres."""

    return {

        # Comparaison des forces de régularisation

        "logistic_regression": [
            {"C": 0.1},
            {"C": 1.0},
            {"C": 10.0}
        ],

        # Comparaison du nombre d'arbres

        "random_forest": [
            {"n_estimators": 100},
            {"n_estimators": 200},
            {"n_estimators": 300}
        ],

        # Comparaison du nombre d'arbres,
        # de la profondeur et du taux d'apprentissage

        "xgboost": [
            {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1
            },
            {
                "n_estimators": 200,
                "max_depth": 6,
                "learning_rate": 0.1
            },
            {
                "n_estimators": 100,
                "max_depth": 4,
                "learning_rate": 0.1
            },
            {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.05
            }
        ]
    }


# ==================================================
# 11. Calcul des métriques de validation
# ==================================================

def calculate_metrics(pipeline, X_val, y_val, threshold):
    """Calculer les performances sur le jeu de validation."""

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {

        "validation_accuracy": float(
            accuracy_score(y_val, predictions)
        ),

        "validation_precision": float(
            precision_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "validation_recall": float(
            recall_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "validation_f1": float(
            f1_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "validation_roc_auc": float(
            roc_auc_score(y_val, probabilities)
        ),

        "validation_pr_auc": float(
            average_precision_score(
                y_val,
                probabilities
            )
        ),

        "threshold": float(threshold)
    }


# ==================================================
# 12. Types autorisés pour la sérialisation skops
# ==================================================

def get_trusted_types(model_name):
    """
    Autoriser uniquement les types nécessaires
    aux modèles entraînés localement.
    """

    trusted_types = {

        "logistic_regression": [],

        "random_forest": [
            "sklearn.tree._tree.Tree"
        ],

        "xgboost": [
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier"
        ]
    }

    return trusted_types.get(model_name, [])


# ==================================================
# 13. Entraînement normal pour DVC
# ==================================================

def run_training():
    """Entraîner les modèles avec les paramètres retenus."""

    X_train, X_val, y_train, y_val = load_data()

    models = create_models(y_train, load_params())

    results = []

    for name, model in models.items():

        print("\n" + "=" * 60)
        print("Entraînement du modèle :", name)
        print("=" * 60)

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

    with open(
        MODELS_DIR / "validation_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nTous les modèles ont été entraînés.")


# ==================================================
# 14. Expérimentations automatiques avec MLflow
# ==================================================

def run_experiments(tracking_uri, experiment_name):
    """Tester plusieurs hyperparamètres avec MLflow."""

    configure_mlflow(tracking_uri, experiment_name)

    X_train, X_val, y_train, y_val = load_data()

    base_params = load_params()

    results = []
    failed_experiments = []

    print("\nModèles sélectionnés :", EXPERIMENT_MODELS)

    for model_name, configurations in get_experiment_configs().items():

        # Ignorer les modèles non sélectionnés

        if model_name not in EXPERIMENT_MODELS:
            continue

        for index, config in enumerate(configurations, start=1):

            run_name = f"{model_name}_config_{index}"

            print("\n" + "=" * 60)
            print("Expérimentation :", run_name)
            print("Hyperparamètres :", config)
            print("=" * 60)

            try:

                # Copier les paramètres de référence

                params = deepcopy(base_params)

                # Appliquer les nouveaux hyperparamètres

                params[model_name].update(config)

                # Créer le modèle

                model = create_models(
                    y_train,
                    params
                )[model_name]

                pipeline = create_pipeline(model)

                with mlflow.start_run(run_name=run_name) as run:

                    # Informations générales

                    mlflow.log_param(
                        "model_name",
                        model_name
                    )

                    mlflow.log_param(
                        "configuration",
                        index
                    )

                    # Enregistrement des hyperparamètres

                    mlflow.log_params(
                        model.get_params(deep=False)
                    )

                    # Informations sur les données

                    mlflow.log_param(
                        "train_size",
                        len(X_train)
                    )

                    mlflow.log_param(
                        "validation_size",
                        len(X_val)
                    )

                    # Mesure du temps d'entraînement

                    start_time = time.perf_counter()

                    pipeline.fit(X_train, y_train)

                    training_time = (
                        time.perf_counter() - start_time
                    )

                    # Recherche du meilleur seuil

                    threshold, _, _ = find_best_threshold(
                        pipeline,
                        X_val,
                        y_val
                    )

                    # Calcul des métriques

                    metrics = calculate_metrics(
                        pipeline,
                        X_val,
                        y_val,
                        threshold
                    )

                    metrics["training_time"] = training_time

                    # Enregistrement des métriques MLflow

                    mlflow.log_metrics(metrics)

                    # Métadonnées du modèle

                    metadata = {
                        "model_name": model_name,
                        "threshold": threshold,
                        "features": list(X_train.columns),
                        "hyperparameters": config
                    }

                    mlflow.log_dict(
                        metadata,
                        "metadata.json"
                    )

                    # ======================================
                    # Correction sérialisation skops
                    # ======================================

                    trusted_types = get_trusted_types(
                        model_name
                    )

                    # Sauvegarde du pipeline complet

                    model_info = mlflow.sklearn.log_model(
                        pipeline,
                        name="model",
                        input_example=X_train.head(5),
                        serialization_format="skops",
                        skops_trusted_types=trusted_types
                    )

                    # Conservation des résultats

                    results.append({
                        "run_id": run.info.run_id,
                        "model_uri": model_info.model_uri,
                        "model": model_name,
                        "configuration": index,
                        **config,
                        **metrics
                    })

                    # Affichage des résultats

                    print(
                        "Accuracy :",
                        metrics["validation_accuracy"]
                    )

                    print(
                        "Precision :",
                        metrics["validation_precision"]
                    )

                    print(
                        "Recall :",
                        metrics["validation_recall"]
                    )

                    print(
                        "F1-score :",
                        metrics["validation_f1"]
                    )

                    print(
                        "ROC-AUC :",
                        metrics["validation_roc_auc"]
                    )

                    print(
                        "PR-AUC :",
                        metrics["validation_pr_auc"]
                    )

                    print(
                        "Meilleur seuil :",
                        threshold
                    )

                    print(
                        f"Durée : {training_time:.2f} secondes"
                    )

                    print(
                        "URI du modèle :",
                        model_info.model_uri
                    )

                    print(
                        "Expérimentation terminée avec succès."
                    )

            except Exception as error:

                failed_experiments.append({
                    "run_name": run_name,
                    "error": str(error)
                })

                print("\nÉCHEC DE L'EXPÉRIMENTATION")
                print("Run :", run_name)
                print("Erreur :", error)

                # Continuer avec la configuration suivante

                continue

    # ==================================================
    # Bilan des expérimentations
    # ==================================================

    print("\n" + "=" * 60)
    print("BILAN DES EXPERIMENTATIONS")
    print("=" * 60)

    print("Expérimentations réussies :", len(results))
    print("Expérimentations échouées :", len(failed_experiments))

    if failed_experiments:

        print("\nListe des expérimentations échouées :")

        for experiment in failed_experiments:
            print(experiment["run_name"])
            print(experiment["error"])

    if not results:

        raise RuntimeError(
            "Aucune expérimentation n'a réussi."
        )

    # Création du tableau comparatif

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by=[
            "validation_f1",
            "validation_pr_auc"
        ],
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 60)
    print("COMPARAISON DES EXPERIMENTATIONS")
    print("=" * 60)

    columns = [
        "model",
        "configuration",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "validation_pr_auc",
        "training_time"
    ]

    print(
        comparison[columns].to_string(index=False)
    )

    print("\nMeilleure configuration de cette exécution :")

    print(comparison.iloc[0])

    # Signaler un échec partiel au système d'orchestration

    if failed_experiments:

        raise RuntimeError(
            f"{len(failed_experiments)} "
            "expérimentation(s) ont échoué."
        )

    return comparison


# ==================================================
# 15. Arguments de la ligne de commande
# ==================================================

def parse_args():
    """Configurer les modes d'exécution."""

    parser = argparse.ArgumentParser(
        description="Entraînement des modèles de fraude bancaire"
    )

    parser.add_argument(
        "--tune",
        action="store_true",
        help="Lancer les expérimentations MLflow"
    )

    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5000"
    )

    parser.add_argument(
        "--experiment-name",
        default="fraud-detection"
    )

    return parser.parse_args()


# ==================================================
# 16. Point d'entrée principal
# ==================================================

def main():

    args = parse_args()

    if args.tune:

        run_experiments(
            args.tracking_uri,
            args.experiment_name
        )

    else:

        run_training()


if __name__ == "__main__":
    main()