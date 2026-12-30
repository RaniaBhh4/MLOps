FROM python:3.10-slim

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY app.py model_pipeline.py adult.data.csv adult.test.csv ./
COPY artefacts/task5_modele_statut.joblib ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
