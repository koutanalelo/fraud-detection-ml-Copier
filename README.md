# Détection des transactions bancaires frauduleuses par le Machine Learning

## Présentation du projet

Ce projet consiste à développer un système intelligent basé sur le Machine Learning permettant de détecter automatiquement les transactions bancaires frauduleuses à partir de données historiques.

## Problématique

Comment exploiter les données historiques des transactions bancaires afin de développer un modèle capable d'identifier automatiquement les opérations frauduleuses et de distinguer les transactions légitimes des transactions suspectes ?

## Objectifs du projet

- Collecter et analyser les données de transactions bancaires.
- Réaliser une analyse exploratoire des données.
- Nettoyer et préparer les données.
- Développer et comparer plusieurs modèles de classification.
- Évaluer les performances des modèles.
- Mettre en place une démarche MLOps.
- Automatiser les pipelines d'entraînement et de validation.
- Déployer le modèle et surveiller ses performances.

## Algorithmes envisagés

- Logistic Regression
- Random Forest
- XGBoost

## Technologies utilisées

- Python
- Pandas et NumPy
- Matplotlib et Seaborn
- Scikit-learn et XGBoost
- MLflow
- DVC
- Git et GitHub
- FastAPI
- Docker
- GitHub Actions

## Organisation de l'équipe

| Membre | Responsabilité principale |
|---|---|
| Nadia | Chef de projet, analyse exploratoire et Logistic Regression |
| Mohamed | Préparation des données, Random Forest et XGBoost |
| Fouleye | MLOps, automatisation et déploiement |

## Organisation du dépôt

- `data/` : données brutes et préparées.
- `notebooks/` : notebooks d'analyse et d'expérimentation.
- `src/` : scripts Python.
- `models/` : modèles entraînés.
- `api/` : API de prédiction.
- `tests/` : tests automatisés.
- `mlops/` : configuration MLOps.
- `docs/` : documentation du projet.

## Démarche MLOps

```
données (DVC) → preprocessing → entraînement → sélection → évaluation
      → porte qualité → image Docker → déploiement → monitoring
```

Le guide complet (installation, API, déploiement, monitoring) est dans [docs/mlops.md](docs/mlops.md).

Démarrage rapide :

```bash
pip install -r requirements.txt
dvc pull data/raw/creditcard.csv.dvc   # dataset
dvc repro                              # entraînement et validation
docker compose up -d --build           # API, Prometheus et Grafana
```

La documentation interactive de l'API est ensuite disponible sur http://localhost:8000/docs.

## Équipe

Projet réalisé par Nadia, Mohamed et Fouleye.
