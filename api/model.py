"""Chargement du modèle retenu par le pipeline DVC."""

import json
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd


class FraudModel:

    def __init__(self, models_dir, metrics_path):
        models_dir = Path(models_dir)

        self.pipeline = joblib.load(models_dir / "best_model.joblib")
        metadata = self._read_json(models_dir / "best_model_metadata.json")

        self.name = metadata["model_name"]
        self.version = metadata["model_version"]
        self.threshold = metadata["threshold"]
        self.features = metadata["features"]

        self.reference = self._read_json(
            models_dir / "monitoring_reference.json"
        )
        self.baseline = self._read_json(metrics_path)[self.name]

    @staticmethod
    def _read_json(path):
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    def predict(self, transactions):
        """Prédire une liste de transactions (dictionnaires)."""

        data = pd.DataFrame(transactions)[self.features]
        probabilities = self.pipeline.predict_proba(data)[:, 1]

        # Le seuil optimisé en validation remplace le 0,5 par défaut
        return [
            {
                "transaction_id": str(uuid4()),
                "fraud_probability": float(probability),
                "is_fraud": bool(probability >= self.threshold)
            }
            for probability in probabilities
        ]
