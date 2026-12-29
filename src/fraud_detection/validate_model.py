"""Porte qualité : bloquer le déploiement d'un modèle insuffisant."""

import json
import sys
from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
PARAMS_PATH = BASE_DIR / "params.yaml"


def check_quality(metrics, thresholds):
    """Comparer chaque métrique à son seuil minimal."""

    return {
        name: {
            "value": metrics[name],
            "minimum": minimum,
            "passed": metrics[name] >= minimum
        }
        for name, minimum in thresholds.items()
    }


def main():

    with open(PARAMS_PATH, encoding="utf-8") as file:
        thresholds = yaml.safe_load(file)["quality_gate"]

    with open(
        MODELS_DIR / "best_model_metadata.json",
        encoding="utf-8"
    ) as file:
        model_name = json.load(file)["model_name"]

    with open(DOCS_DIR / "metrics.json", encoding="utf-8") as file:
        metrics = json.load(file)[model_name]

    checks = check_quality(metrics, thresholds)
    passed = all(check["passed"] for check in checks.values())

    with open(
        DOCS_DIR / "validation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {"model_name": model_name, "passed": passed, "checks": checks},
            file,
            indent=4
        )

    print("Modèle contrôlé :", model_name)

    for name, check in checks.items():
        status = "OK" if check["passed"] else "ECHEC"
        print(
            f"{status:5} {name} = {check['value']:.4f} "
            f"(minimum {check['minimum']})"
        )

    if not passed:
        sys.exit("Modèle refusé : performances insuffisantes.")

    print("Modèle validé pour le déploiement.")


if __name__ == "__main__":
    main()
