FROM python:3.11-slim

WORKDIR /app

# Installation des dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code source, des schémas SQL et des benchmarks empiriques
COPY sql/ ./sql/
COPY data/raw/ ./data/raw/
COPY src/ ./src/
COPY app/ ./app/
COPY tests/ ./tests/

# Génération de la base analytique DuckDB et vérification par les tests unitaires
RUN python src/ingestion/fetch_hf_models.py && pytest

EXPOSE 7860

CMD ["streamlit", "run", "app/main.py", "--server.port=7860", "--server.address=0.0.0.0"]