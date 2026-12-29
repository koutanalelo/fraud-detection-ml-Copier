"""Tests unitaires des scripts de src/, sans le dataset réel."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import BASE_DIR, make_transactions

from fraud_detection import preprocessing
from fraud_detection import select_model
from fraud_detection import train
from fraud_detection.validate_model import check_quality


@pytest.fixture
def dataset():
    data = make_transactions(1000)
    data["Class"] = [1] * 50 + [0] * 950
    return data


def test_clean_data_removes_duplicates(dataset):
    duplicated = pd.concat([dataset, dataset.head(10)])
    assert len(preprocessing.clean_data(duplicated)) == 1000


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_clean_data_rejects_invalid_values(dataset, value):
    dataset.loc[0, "V1"] = value
    with pytest.raises(ValueError):
        preprocessing.clean_data(dataset)


def test_split_is_stratified_without_overlap(dataset):
    parts = preprocessing.split_data(dataset)
    X_parts, y_parts = parts[:3], parts[3:]

    assert [len(X) for X in X_parts] == [640, 160, 200]
    assert [int(y.sum()) for y in y_parts] == [32, 8, 10]

    indexes = np.concatenate([X.index for X in X_parts])
    assert len(set(indexes)) == 1000


def test_models_use_params_file(dataset):
    params = train.load_params()
    models = train.create_models(dataset["Class"], params)

    assert set(models) == {"logistic_regression", "random_forest", "xgboost"}
    assert (
        models["random_forest"].n_estimators
        == params["random_forest"]["n_estimators"]
    )
    assert models["xgboost"].scale_pos_weight == 950 / 50


def test_threshold_maximises_f1(dataset):
    X, y = dataset.drop(columns="Class"), dataset["Class"]

    class FakePipeline:
        def predict_proba(self, X):
            scores = np.where(y == 1, 0.9, 0.2)
            return np.column_stack([1 - scores, scores])

    threshold, f1, pr_auc = train.find_best_threshold(FakePipeline(), X, y)

    assert threshold == 0.9
    assert f1 == pytest.approx(1)
    assert pr_auc == pytest.approx(1)


def test_best_f1_is_selected(tmp_path, monkeypatch):
    monkeypatch.setattr(select_model, "MODELS_DIR", tmp_path)

    results = [
        {"model_name": name, "validation_f1": f1,
         "validation_pr_auc": pr_auc, "threshold": 0.5}
        for name, f1, pr_auc in [("a", 0.8, 0.9), ("b", 0.9, 0.7),
                                 ("c", 0.9, 0.8)]
    ]
    for result in results:
        (tmp_path / f"{result['model_name']}.joblib").write_text(
            result["model_name"]
        )
    (tmp_path / "validation_results.json").write_text(json.dumps(results))

    select_model.select_best_model()

    # b et c sont à égalité : la PR-AUC départage
    assert (tmp_path / "best_model.joblib").read_text() == "c"


def test_quality_gate():
    checks = check_quality(
        {"recall": 0.7, "precision": 0.5}, {"recall": 0.7, "precision": 0.8}
    )
    assert checks["recall"]["passed"]
    assert not checks["precision"]["passed"]


def test_ml_versions_match_between_training_and_api():
    def versions(name):
        lines = (BASE_DIR / name).read_text(encoding="utf-8").splitlines()
        return dict(
            line.replace("xgboost-cpu", "xgboost").split("==")
            for line in lines
            if "==" in line
        )

    training = versions("requirements.txt")
    serving = versions("requirements-api.txt")

    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib"):
        assert training[package] == serving[package]
