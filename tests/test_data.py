from pathlib import Path

import pandas as pd
import pytest


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/raw/creditcard.csv"
)


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(DATA_PATH)


# Test 1 : vérifier l'existence du dataset
def test_dataset_exists():
    assert DATA_PATH.is_file(), "Le dataset est introuvable"


# Test 2 : vérifier le nombre de transactions
def test_dataset_size(dataset):
    assert len(dataset) == 284807


# Test 3 : vérifier les colonnes
def test_dataset_columns(dataset):
    expected_columns = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", "Class"]
    )

    assert list(dataset.columns) == expected_columns


# Test 4 : vérifier les valeurs manquantes
def test_no_missing_values(dataset):
    assert dataset.isnull().sum().sum() == 0


# Test 5 : vérifier les classes
def test_target_values(dataset):
    assert set(dataset["Class"].unique()) == {0, 1}


# Test 6 : vérifier le nombre de fraudes
def test_fraud_count(dataset):
    assert (dataset["Class"] == 1).sum() == 492


# Test 7 : vérifier les transactions légitimes
def test_legitimate_count(dataset):
    assert (dataset["Class"] == 0).sum() == 284315


# Test 8 : vérifier les montants
def test_transaction_amount(dataset):
    assert (dataset["Amount"] >= 0).all()


# Test 9 : vérifier les types de données
def test_numeric_columns(dataset):
    assert all(
        pd.api.types.is_numeric_dtype(dataset[column])
        for column in dataset.columns
    )