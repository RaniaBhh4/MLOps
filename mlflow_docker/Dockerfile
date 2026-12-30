FROM python:3.10-slim

RUN pip install --no-cache-dir mlflow==3.18.0

VOLUME /mlflow

EXPOSE 5000

CMD ["mlflow", "server", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--artifacts-destination", "/mlflow/artifacts", "--host", "0.0.0.0", "--port", "5000", "--workers", "1"]
