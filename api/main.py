"""API de détection des transactions frauduleuses.

Lancement : uvicorn --factory api.main:create_app
"""

import logging
import os
import secrets
import sqlite3
import time
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import APIKeyHeader
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest
)

from api.model import FraudModel
from api.schemas import (
    Batch,
    BatchPrediction,
    Feedback,
    Prediction,
    Transaction
)
from api.storage import PredictionStore
from mlops.monitoring import drift_report, performance_report


BASE_DIR = Path(__file__).resolve().parents[1]

# Nombre de transactions récentes analysées par le monitoring
MONITORING_WINDOW = 5000

# Le rapport est recalculé au plus une fois par minute pour /metrics
REPORT_CACHE_SECONDS = 60

logger = logging.getLogger("uvicorn.error")


class Metrics:
    """Indicateurs exposés à Prometheus."""

    def __init__(self, model):
        self.registry = CollectorRegistry()

        self.predictions = Counter(
            "fraud_predictions_total",
            "Transactions analysées",
            ["decision"],
            registry=self.registry
        )
        self.latency = Histogram(
            "fraud_prediction_seconds",
            "Durée de calcul des prédictions",
            registry=self.registry
        )
        self.storage_errors = Counter(
            "fraud_storage_errors_total",
            "Prédictions non enregistrées",
            registry=self.registry
        )
        self.max_psi = Gauge(
            "fraud_drift_max_psi",
            "Dérive maximale observée (PSI)",
            registry=self.registry
        )
        self.precision = Gauge(
            "fraud_live_precision",
            "Précision sur les transactions vérifiées",
            registry=self.registry
        )
        self.recall = Gauge(
            "fraud_live_recall",
            "Rappel sur les transactions vérifiées",
            registry=self.registry
        )
        self.alert = Gauge(
            "fraud_monitoring_alert",
            "1 si le contrôle est en alerte",
            ["check"],
            registry=self.registry
        )
        Gauge(
            "fraud_model_info",
            "Modèle en production",
            ["model_name", "model_version"],
            registry=self.registry
        ).labels(model.name, model.version).set(1)

        # Créer les séries dès le démarrage pour des graphiques complets
        for decision in ("fraud", "legitimate"):
            self.predictions.labels(decision)

    def update(self, report):
        """Reporter le rapport de monitoring dans les jauges."""

        nan = float("nan")
        drift, performance = report["drift"], report["performance"]

        self.max_psi.set(drift.get("max_psi", nan))

        for name, gauge in (
            ("precision", self.precision),
            ("recall", self.recall)
        ):
            value = performance[name]
            gauge.set(nan if value is None else value)

        for check, content in report.items():
            self.alert.labels(check).set(content["status"] == "alert")


def create_app(
    models_dir=None, metrics_path=None, db_path=None, api_key=None
):
    """Créer l'application. Sans argument, lit les variables d'env."""

    models_dir = models_dir or os.getenv(
        "MODELS_DIR", BASE_DIR / "models"
    )
    metrics_path = metrics_path or os.getenv(
        "METRICS_PATH", BASE_DIR / "docs" / "metrics.json"
    )
    db_path = db_path or os.getenv(
        "DB_PATH", BASE_DIR / "monitoring_data" / "predictions.db"
    )
    api_key = api_key or os.getenv("API_KEY")

    model = FraudModel(models_dir, metrics_path)
    store = PredictionStore(db_path)
    metrics = Metrics(model)

    if not api_key:
        logger.warning("API_KEY absente : l'API est ouverte à tous.")

    app = FastAPI(
        title="Détection des transactions frauduleuses",
        version=model.version
    )

    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def check_key(key: str | None = Depends(key_header)):
        if api_key and not secrets.compare_digest(
            (key or "").encode(), api_key.encode()
        ):
            raise HTTPException(401, "Clé API absente ou invalide")

    protected = [Depends(check_key)]

    def analyse(transactions):
        rows = [item.model_dump() for item in transactions]

        with metrics.latency.time():
            results = model.predict(rows)

        for result in results:
            decision = "fraud" if result["is_fraud"] else "legitimate"
            metrics.predictions.labels(decision).inc()

        # Une panne de l'historique ne doit pas bloquer la détection
        try:
            store.save(model.name, rows, results)
        except sqlite3.Error:
            metrics.storage_errors.inc()
            logger.exception("Prédictions non enregistrées")

        return results

    def build_report():
        features, probabilities = store.recent(MONITORING_WINDOW)
        predictions, actuals = store.labelled(MONITORING_WINDOW)

        return {
            "drift": drift_report(
                model.reference, pd.DataFrame(features), probabilities
            ),
            "performance": performance_report(
                model.baseline, predictions, actuals
            )
        }

    cache = {"expires": 0.0}
    cache_lock = Lock()

    def refresh_gauges():
        with cache_lock:
            if time.monotonic() >= cache["expires"]:
                metrics.update(build_report())
                cache["expires"] = time.monotonic() + REPORT_CACHE_SECONDS

    @app.get("/health", tags=["Exploitation"])
    def health():
        """Vérifier que l'API répond et quel modèle est chargé."""

        return {
            "status": "ok",
            "model_name": model.name,
            "model_version": model.version,
            "threshold": model.threshold
        }

    @app.post(
        "/predict",
        response_model=Prediction,
        dependencies=protected,
        tags=["Détection"]
    )
    def predict(transaction: Transaction):
        """Analyser une transaction."""

        return analyse([transaction])[0]

    @app.post(
        "/predict/batch",
        response_model=BatchPrediction,
        dependencies=protected,
        tags=["Détection"]
    )
    def predict_batch(batch: Batch):
        """Analyser jusqu'à 1000 transactions."""

        return {"predictions": analyse(batch.transactions)}

    @app.post(
        "/feedback",
        status_code=204,
        dependencies=protected,
        tags=["Monitoring"]
    )
    def feedback(item: Feedback):
        """Indiquer la vraie classe d'une transaction après enquête."""

        if not store.set_actual(item.transaction_id, item.is_fraud):
            raise HTTPException(404, "Transaction inconnue")

    @app.get("/monitoring", dependencies=protected, tags=["Monitoring"])
    def monitoring():
        """Dérive des données et performances en production."""

        return build_report()

    @app.get("/metrics", tags=["Monitoring"])
    def prometheus_metrics():
        """Indicateurs au format Prometheus."""

        refresh_gauges()

        return Response(
            generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST
        )

    return app
