"""Historique des prédictions et des vérifications (SQLite)."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    transaction_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    features TEXT NOT NULL,
    probability REAL NOT NULL,
    is_fraud INTEGER NOT NULL,
    actual INTEGER
)
"""


class PredictionStore:

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def save(self, model_name, transactions, results):
        """Enregistrer les prédictions renvoyées au client."""

        now = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                result["transaction_id"],
                now,
                model_name,
                json.dumps(transaction),
                result["fraud_probability"],
                int(result["is_fraud"])
            )
            for transaction, result in zip(transactions, results)
        ]

        with closing(self._connect()) as connection, connection:
            connection.executemany(
                "INSERT INTO predictions (transaction_id, created_at, "
                "model_name, features, probability, is_fraud) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows
            )

    def set_actual(self, transaction_id, is_fraud):
        """Enregistrer la vraie classe. Renvoie False si inconnue."""

        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "UPDATE predictions SET actual = ? "
                "WHERE transaction_id = ?",
                (int(is_fraud), transaction_id)
            )
            return cursor.rowcount == 1

    def recent(self, limit):
        """Dernières prédictions : (features, probabilité)."""

        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT features, probability FROM predictions "
                "ORDER BY rowid DESC LIMIT ?",
                (limit,)
            ).fetchall()

        return (
            [json.loads(features) for features, _ in rows],
            [probability for _, probability in rows]
        )

    def labelled(self, limit):
        """Dernières transactions vérifiées : (prédiction, réalité)."""

        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT is_fraud, actual FROM predictions "
                "WHERE actual IS NOT NULL ORDER BY rowid DESC LIMIT ?",
                (limit,)
            ).fetchall()

        return [row[0] for row in rows], [row[1] for row in rows]
