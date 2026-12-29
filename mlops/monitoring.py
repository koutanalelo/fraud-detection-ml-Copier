"""Calcul de la dérive des données et des performances en production."""

import numpy as np


# Seuils usuels du PSI (Population Stability Index)
PSI_WARNING = 0.10
PSI_ALERT = 0.25

# En dessous, les indicateurs sont trop bruités pour être interprétés
MIN_SAMPLES_DRIFT = 500
MIN_FRAUDS_PERFORMANCE = 20

# Baisse tolérée par rapport aux métriques du jeu de test
MAX_PERFORMANCE_DROP = 0.10

# Time mesure les secondes écoulées depuis le début du dataset :
# il change forcément en production, sa dérive n'a pas de sens.
IGNORED_FEATURES = {"Time"}


def build_profile(values, bins=10):
    """Résumer une distribution par ses quantiles et ses proportions."""

    quantiles = np.linspace(0, 1, bins + 1)[1:-1]
    edges = np.unique(np.quantile(values, quantiles))

    return {
        "edges": edges.tolist(),
        "proportions": bin_proportions(values, edges).tolist()
    }


def bin_proportions(values, edges):
    """Calculer la part des valeurs dans chaque intervalle."""

    indexes = np.searchsorted(edges, values, side="right")
    counts = np.bincount(indexes, minlength=len(edges) + 1)

    return counts / counts.sum()


def compute_psi(profile, values):
    """Mesurer l'écart entre la référence et les valeurs observées."""

    epsilon = 1e-4
    expected = np.clip(profile["proportions"], epsilon, None)
    actual = np.clip(
        bin_proportions(values, np.array(profile["edges"])),
        epsilon,
        None
    )

    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_status(psi):
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WARNING:
        return "warning"
    return "ok"


def drift_report(reference, features, probabilities):
    """Comparer les transactions récentes au profil d'entraînement.

    features : DataFrame des transactions reçues par l'API.
    """

    count = len(features)

    if count < MIN_SAMPLES_DRIFT:
        return {
            "status": "insufficient_data",
            "samples": count,
            "samples_required": MIN_SAMPLES_DRIFT
        }

    psi = {
        name: compute_psi(profile, features[name].to_numpy())
        for name, profile in reference["features"].items()
    }
    score_psi = compute_psi(reference["score"], np.asarray(probabilities))
    worst = max([*psi.values(), score_psi])

    return {
        "status": drift_status(worst),
        "samples": count,
        "max_psi": worst,
        "score_psi": score_psi,
        "drifted_features": {
            name: value
            for name, value in sorted(
                psi.items(), key=lambda item: -item[1]
            )
            if value >= PSI_WARNING
        }
    }


def performance_report(baseline, predictions, actuals):
    """Mesurer les performances sur les transactions vérifiées.

    baseline : métriques du modèle sur le jeu de test.
    """

    predictions = np.asarray(predictions, dtype=int)
    actuals = np.asarray(actuals, dtype=int)

    tp = int(((predictions == 1) & (actuals == 1)).sum())
    fp = int(((predictions == 1) & (actuals == 0)).sum())
    fn = int(((predictions == 0) & (actuals == 1)).sum())

    report = {
        "labelled": len(actuals),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None
    }

    if tp + fn < MIN_FRAUDS_PERFORMANCE:
        report["status"] = "insufficient_data"
        report["frauds_required"] = MIN_FRAUDS_PERFORMANCE
        return report

    degraded = [
        name
        for name in ("precision", "recall")
        if (report[name] or 0.0) < baseline[name] - MAX_PERFORMANCE_DROP
    ]
    report["status"] = "alert" if degraded else "ok"
    report["degraded_metrics"] = degraded

    return report
