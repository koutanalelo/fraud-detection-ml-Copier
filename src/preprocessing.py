from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


def load_data():
    """Charger les données bancaires."""

    df = pd.read_csv(DATA_PATH)

    print("Dataset chargé avec succès.")
    print("Dimensions initiales :", df.shape)

    return df


def clean_data(df):
    """Vérifier et nettoyer les données bancaires."""

    print("Valeurs manquantes :", df.isnull().sum().sum())
    print("Nombre de doublons :", df.duplicated().sum())

    # Vérifier les valeurs manquantes
    if df.isnull().any().any():
        raise ValueError("Le dataset contient des valeurs manquantes.")

    # Vérifier les valeurs infinies
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Le dataset contient des valeurs infinies.")

    # Supprimer les doublons, conformément au travail de Nadia
    df_clean = df.drop_duplicates().copy()

    print("Dimensions après nettoyage :", df_clean.shape)
    print("Doublons restants :", df_clean.duplicated().sum())

    print("\nRépartition des classes après nettoyage :")
    print(df_clean["Class"].value_counts())

    return df_clean


def split_data(df):
    """Séparer les données en entraînement, validation et test."""

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Première séparation : 80 % entraînement, 20 % test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Deuxième séparation : entraînement et validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_data(df_clean, X_train, X_val, X_test,
              y_train, y_val, y_test):
    """Sauvegarder les données préparées."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Dataset nettoyé
    df_clean.to_csv(
        OUTPUT_DIR / "creditcard_clean.csv",
        index=False
    )

    # Variables explicatives
    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_val.to_csv(OUTPUT_DIR / "X_val.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

    # Variables cibles
    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_val.to_csv(OUTPUT_DIR / "y_val.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

    print("\nSauvegarde terminée.")

    print("Entraînement :", X_train.shape)
    print("Validation :", X_val.shape)
    print("Test :", X_test.shape)

    print("\nNombre de fraudes :")
    print("Entraînement :", y_train.sum())
    print("Validation :", y_val.sum())
    print("Test :", y_test.sum())


if __name__ == "__main__":

    df = load_data()

    df_clean = clean_data(df)

    datasets = split_data(df_clean)

    save_data(df_clean, *datasets)