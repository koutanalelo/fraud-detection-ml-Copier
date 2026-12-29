FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/data/predictions.db

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ api/
COPY mlops/__init__.py mlops/monitoring.py mlops/
# Fichiers produits par `dvc repro`, à lancer avant la construction
COPY models/best_model.joblib \
     models/best_model_metadata.json \
     models/monitoring_reference.json \
     models/
COPY docs/metrics.json docs/

RUN useradd --create-home app && mkdir /data && chown app /data
USER app
VOLUME /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD \
    python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=4)"

# PORT est imposé par certains hébergeurs (Render)
CMD ["sh", "-c", "exec uvicorn --factory api.main:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
