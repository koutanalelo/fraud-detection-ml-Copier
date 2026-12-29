import numpy as np
from conftest import make_transactions

from mlops.monitoring import (
    build_profile,
    compute_psi,
    drift_report,
    performance_report
)


BASELINE = {"precision": 0.9, "recall": 0.7}


def test_psi_is_low_without_drift():
    rng = np.random.default_rng(0)
    profile = build_profile(rng.normal(size=10000))

    assert compute_psi(profile, rng.normal(size=5000)) < 0.02


def test_psi_is_high_with_drift():
    rng = np.random.default_rng(0)
    profile = build_profile(rng.normal(size=10000))

    assert compute_psi(profile, rng.normal(2, 1, size=5000)) > 0.25


def test_constant_feature_is_supported():
    profile = build_profile(np.zeros(1000))
    assert compute_psi(profile, np.zeros(500)) == 0


def test_drift_needs_enough_samples():
    report = drift_report({}, make_transactions(10), [0.1] * 10)
    assert report["status"] == "insufficient_data"


def test_performance_needs_enough_frauds():
    report = performance_report(BASELINE, [1] * 5, [1] * 5)

    assert report["status"] == "insufficient_data"
    assert report["recall"] == 1.0


def test_performance_without_feedback():
    report = performance_report(BASELINE, [], [])

    assert report["status"] == "insufficient_data"
    assert report["precision"] is None


def test_stable_performance():
    report = performance_report(
        BASELINE, [1] * 28 + [0] * 12 + [0] * 100, [1] * 40 + [0] * 100
    )
    assert report["status"] == "ok"
    assert report["recall"] == 0.7


def test_degraded_recall_raises_alert():
    report = performance_report(
        BASELINE, [1] * 10 + [0] * 30, [1] * 40
    )
    assert report["status"] == "alert"
    assert report["degraded_metrics"] == ["recall"]


def test_no_detected_fraud_raises_alert():
    report = performance_report(BASELINE, [0] * 30, [1] * 30)
    assert set(report["degraded_metrics"]) == {"precision", "recall"}
