# Guide MLOps

Ce guide s'adresse à l'équipe du projet : relancer le pipeline, utiliser l'API, déployer et surveiller le modèle.

## 1. Données et pipeline (DVC)

Le dataset est versionné par DVC et stocké sur Google Drive. Si la commande `dvc` est introuvable, utiliser `python -m dvc`.

```bash
dvc pull data/raw/creditcard.csv.dvc   # récupérer le dataset
dvc repro                              # exécuter les étapes modifiées
dvc metrics show                       # afficher les performances
dvc params diff                        # comparer les hyperparamètres
```

| Étape | Script | Résultat |
|---|---|---|
| `preprocessing` | `src/fraud_detection/preprocessing.py` | données nettoyées, séparées en 64 % / 16 % / 20 % |
| `training` | `src/fraud_detection/train.py` | trois modèles et leur seuil de décision |
| `selection` | `src/fraud_detection/select_model.py` | meilleur F1-score de validation |
| `evaluation` | `src/fraud_detection/evaluate.py` | métriques sur le jeu de test |
| `validation` | `src/fraud_detection/validate_model.py` | porte qualité, bloque un modèle insuffisant |
| `monitoring_reference` | `mlops/build_reference.py` | profil utilisé pour détecter la dérive |

### Modifier un modèle

Les hyperparamètres sont dans `params.yaml`. Les modifier, lancer `dvc repro`, puis versionner `params.yaml`, `dvc.lock` et les fichiers de `docs/`. Les seuils de la porte qualité sont dans la section `quality_gate`.

## 2. Tests

```bash
python -m pytest
```

| Fichier | Contrôle | Dataset requis |
|---|---|---|
| `tests/test_data.py` | qualité du dataset brut | oui |
| `tests/test_pipeline.py` | scripts de `src/` | non |
| `tests/test_monitoring.py` | dérive et performances | non |
| `tests/test_api.py` | API avec un modèle fictif | non |
| `tests/test_model.py` | modèle réel à travers l'API | oui, après `dvc repro` |

## 3. API

```bash
uvicorn --factory api.main:create_app --reload
```

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/predict` | analyser une transaction |
| POST | `/predict/batch` | analyser jusqu'à 1000 transactions |
| POST | `/feedback` | indiquer la vraie classe après enquête |
| GET | `/monitoring` | rapport de dérive et de performance |
| GET | `/metrics` | indicateurs pour Prometheus |
| GET | `/health` | état de l'API |

Les champs attendus sont `Time`, `V1` à `V28` et `Amount`. Si la variable `API_KEY` est définie, l'en-tête `X-API-Key` est obligatoire, sauf pour `/health` et `/metrics`.

## 4. Docker

Lancer `dvc repro` avant de construire l'image, car elle embarque le modèle.

```bash
cp .env.example .env            # renseigner les mots de passe
docker compose up -d --build
python mlops/smoke_test.py http://localhost:8000   # avec API_KEY si définie
```

| Service | Adresse |
|---|---|
| API | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (utilisateur `admin`) |

## 5. CI/CD (GitHub Actions)

À chaque push sur `Fouleye` ou `main`, et à chaque pull request vers `main` :

1. tests unitaires ;
2. téléchargement du dataset, entraînement, porte qualité et tests du modèle ;
3. construction et test de l'image Docker.

Sur `main` uniquement, l'image est ensuite publiée sur GitHub Container Registry, puis déployée.

| Secret GitHub | Usage |
|---|---|
| `GDRIVE_CREDENTIALS_DATA` | accès au dataset |
| `RENDER_DEPLOY_HOOK_URL` | déclenchement du déploiement |

## 6. Mise en ligne sur Render

À faire une seule fois, après la première publication de l'image :

1. sur GitHub, rendre public le package `fraud-detection-api` ;
2. sur Render, créer un *Blueprint* à partir du dépôt : `render.yaml` est détecté ;
3. copier l'URL *Deploy Hook* du service dans le secret `RENDER_DEPLOY_HOOK_URL` ;
4. récupérer la valeur `API_KEY` générée par Render pour appeler l'API.

Sur l'offre gratuite, le disque n'est pas conservé : l'historique du monitoring est perdu à chaque redémarrage. Pour le conserver, il faut un disque persistant monté sur `/data`, ou un serveur utilisant `docker compose`.

## 7. Monitoring du modèle

L'API enregistre chaque prédiction dans une base SQLite. Le monitoring analyse les 5000 dernières.

| Contrôle | Alerte | Minimum requis |
|---|---|---|
| Dérive (PSI par variable et sur le score) | PSI ≥ 0,25 | 500 transactions |
| Performance (précision, rappel) | baisse de plus de 10 points par rapport au test | 20 fraudes vérifiées |

En dessous du minimum, le statut est `insufficient_data`.

La performance dépend des retours envoyés à `/feedback`. Il faut aussi vérifier des transactions jugées légitimes : si seules les alertes sont contrôlées, les fraudes manquées restent invisibles et le rappel est surestimé.

Prometheus évalue quatre alertes (`mlops/prometheus/alerts.yml`) : API indisponible, dérive, performance dégradée, historique incomplet. Elles s'affichent dans Prometheus ; aucun envoi par e-mail n'est configuré.

**En cas d'alerte :** consulter `/monitoring` pour identifier les variables concernées, ajouter les données récentes au dataset, lancer `dvc add` puis `dvc repro`, et déployer si la porte qualité est franchie.
