# Image de l'application Discreta : API FastAPI + page web + poids du BiLSTM.
FROM python:3.11-slim

# Pas de fichiers .pyc, journaux affichés immédiatement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que requirements.txt ne change pas
COPY requirements.txt .
RUN pip install -r requirements.txt

# Code, page web et poids du modèle (le reste est exclu par .dockerignore)
COPY . .

# L'application ne tourne pas en root
RUN useradd --create-home discreta && chown -R discreta /app
USER discreta

EXPOSE 8000

# Docker (et Render) vérifient que l'API répond.
# Le démarrage prend environ 80 s (import de torch puis chargement du BiLSTM) : délai de grâce de 120 s.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=8)"

# Render impose son port par la variable PORT ; en local on garde 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
