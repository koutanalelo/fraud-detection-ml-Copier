import json
import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"


def select_best_model():
    """Sélectionner le meilleur modèle sur les données de validation."""

    with open(
        MODELS_DIR / "validation_results.json",
        encoding="utf-8"
    ) as file:
        results = json.load(file)

    # Sélection selon le F1-score de validation
    # PR-AUC utilisée pour départager les modèles en cas d'égalité
    best_model = max(
        results,
        key=lambda model: (
            model["validation_f1"],
            model["validation_pr_auc"]
        )
    )

    model_name = best_model["model_name"]

    # Copier le meilleur modèle
    shutil.copyfile(
        MODELS_DIR / f"{model_name}.joblib",
        MODELS_DIR / "best_model.joblib"
    )

    # Sauvegarder ses métadonnées
    with open(
        MODELS_DIR / "best_model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(best_model, file, indent=4)

    print("Meilleur modèle :", model_name)
    print("F1-score :", best_model["validation_f1"])
    print("PR-AUC :", best_model["validation_pr_auc"])
    print("Seuil optimal :", best_model["threshold"])

    print("\nMeilleur modèle sauvegardé avec succès.")


if __name__ == "__main__":
    select_best_model()