import json
import os
import subprocess

from pathlib import Path
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task


# ==================================================
# 1. Configuration
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

MLOPS_ENV = Path("/opt/conda/envs/mlops")

PYTHON_PATH = MLOPS_ENV / "bin" / "python"

DVC_PATH = MLOPS_ENV / "bin" / "dvc"

DATA_PATH = PROJECT_DIR / "data/raw/creditcard.csv"

VALIDATION_REPORT = (
    PROJECT_DIR / "docs/validation_report.json"
)


# ==================================================
# 2. Fonction d'exécution des commandes
# ==================================================

def run_command(command):

    environment = os.environ.copy()

    environment["PATH"] = (
        f"{MLOPS_ENV / 'bin'}:"
        + environment.get("PATH", "")
    )

    subprocess.run(
        [str(argument) for argument in command],
        cwd=PROJECT_DIR,
        env=environment,
        check=True
    )


# ==================================================
# 3. Configuration du DAG
# ==================================================

@dag(
    dag_id="fraud_detection_pipeline",

    description=(
        "Pipeline MLOps de détection "
        "des transactions bancaires frauduleuses"
    ),

    start_date=datetime(
        2026, 12, 1, tzinfo=timezone.utc
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    default_args={
        "owner": "fouleye",
        "retries": 2,
        "retry_delay": timedelta(seconds=30)
    },

    tags=["mlops", "fraud", "dvc", "mlflow"]
)
def fraud_detection_pipeline():

    # ==============================================
    # Tâche 1 : Récupération des données DVC
    # ==============================================

    @task
    def pull_dvc_data():

        print("Récupération des données depuis DVC")

        run_command([
            DVC_PATH,
            "pull",
            "data/raw/creditcard.csv.dvc"
        ])

        print("Données récupérées avec succès")


    # ==============================================
    # Tâche 2 : Vérification des données
    # ==============================================

    @task
    def check_data():

        if not DATA_PATH.is_file():

            raise FileNotFoundError(
                f"Fichier introuvable : {DATA_PATH}"
            )

        file_size = DATA_PATH.stat().st_size

        if file_size == 0:

            raise ValueError(
                "Le fichier de données est vide"
            )

        print("Fichier :", DATA_PATH)

        print("Taille :", file_size, "octets")

        print("Données disponibles")

        return {
            "data_path": str(DATA_PATH),
            "file_size": file_size
        }


    # ==============================================
    # Tâche 3 : Exécution du pipeline DVC
    # ==============================================

    @task
    def run_dvc_pipeline(data_info):

        print(
            "Données utilisées :",
            data_info["data_path"]
        )

        print("Lancement du pipeline DVC")

        run_command([
            DVC_PATH,
            "repro"
        ])

        print("Pipeline DVC terminé")


    # ==============================================
    # Tâche 4 : Vérification du Quality Gate
    # ==============================================

    @task(retries=0)
    def check_quality():

        if not VALIDATION_REPORT.is_file():

            raise FileNotFoundError(
                "Rapport de validation introuvable"
            )

        with open(
            VALIDATION_REPORT,
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        if report["passed"] is not True:

            raise ValueError(
                "Quality Gate échoué"
            )

        for metric, check in report["checks"].items():

            print(
                metric,
                "| valeur :", check["value"],
                "| minimum :", check["minimum"]
            )

            if check["passed"] is not True:

                raise ValueError(
                    f"Critère non respecté : {metric}"
                )

        print("Quality Gate : VALIDÉ")

        return report["model_name"]


    # ==============================================
    # Tâche 5 : Enregistrement dans MLflow
    # ==============================================

    @task(retries=0)
    def register_model(model_name):

        print(
            "Enregistrement du modèle :",
            model_name
        )

        run_command([
            PYTHON_PATH,
            "-m",
            "fraud_detection.register_model"
        ])

        print("Modèle enregistré dans MLflow")


    # ==============================================
    # Tâche 6 : Vérification du champion
    # ==============================================

    @task
    def test_champion():

        print("Chargement du modèle champion")

        run_command([
            PYTHON_PATH,
            "-m",
            "fraud_detection.predict"
        ])

        print("Test fonctionnel terminé")


    # ==============================================
    # 4. Dépendances entre les tâches
    # ==============================================

    pull = pull_dvc_data()

    data_info = check_data()

    training = run_dvc_pipeline(data_info)

    validated_model = check_quality()

    registration = register_model(validated_model)

    prediction = test_champion()

    pull >> data_info

    training >> validated_model

    registration >> prediction


# ==================================================
# 5. Instanciation du DAG
# ==================================================

fraud_detection_pipeline()