"""
pipeline_prefect.py - Orchestration du pipeline ML (Tâche 5) avec Prefect.

    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow mlflow
    python pipeline_prefect.py --flow cd
"""

import argparse
import subprocess  # nosec
import sys

import joblib
from prefect import flow, task

from model_pipeline import (
    MLFLOW_URI,
    evaluate_model,
    load_model,
    prepare_data,
    recuperer_modele,
    save_model,
    suivre_entrainement,
    suivre_evaluation,
    suivre_modele,
    train_model,
)

DONNEES_PREPAREES = "donnees_preparees.joblib"
MODELE = "task5_modele_statut.joblib"
ARTEFACTS = "artefacts"
IMAGE = "rania_benhadjhamida_4dasi9_mlops"
IMAGE_HUB = f"raniabhh/{IMAGE}:latest"
CONTENEUR = "api_mlops"
FICHIERS = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def executer(commande):
    """Lance une commande dans le terminal et arrête le pipeline en cas d'erreur."""
    print("Commande :", " ".join(commande))
    resultat = subprocess.run(commande, capture_output=True, text=True)  # nosec
    print(resultat.stdout + resultat.stderr)
    if resultat.returncode != 0:
        raise RuntimeError(f"Échec de : {' '.join(commande)}")


# ------------------------------------------------------------ tâches (tasks)
@task(name="Installer les dépendances")
def installer_dependances():
    executer([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


@task(name="Formatage du code")
def formatage_code():
    executer([sys.executable, "-m", "black"] + FICHIERS)


@task(name="Qualité du code")
def qualite_code():
    executer([sys.executable, "-m", "flake8", "--max-line-length=100"] + FICHIERS)


@task(name="Sécurité du code")
def securite_code():
    executer([sys.executable, "-m", "bandit", "-ll"] + FICHIERS)


@task(name="Tests unitaires")
def tests_unitaires():
    executer([sys.executable, "-m", "pytest", "-v", "tests/"])


@task(name="Préparation des données")
def preparer_donnees():
    data = prepare_data()
    joblib.dump(data, DONNEES_PREPAREES)
    print("X_train :", data["X_train"].shape, "| X_test :", data["X_test"].shape)
    return data


@task(name="Entraînement du modèle")
def entrainer_modele(data):
    model = train_model(data["X_train"], data["y_train"], data["w_train"])
    suivre_entrainement(model)
    return model


@task(name="Sauvegarde du modèle")
def sauvegarder_modele(model, data):
    save_model(
        model,
        MODELE,
        scaler=data["scaler"],
        features=data["features"],
        classes=data["classes"],
    )
    suivre_modele(model, MODELE)
    print("Modèle sauvegardé :", MODELE)


@task(name="Chargement du modèle")
def charger_modele():
    return load_model(MODELE)


@task(name="Évaluation du modèle")
def evaluer_modele(sauvegarde, data):
    scores = evaluate_model(
        sauvegarde["modele"], data["X_test"], data["y_test"], sauvegarde["classes"]
    )
    for nom in ["f1_macro", "accuracy", "balanced_accuracy", "roc_auc_ovr"]:
        print(f"{nom:<18}: {scores[nom]:.3f}")
    print(scores["report"])
    suivre_evaluation(sauvegarde["modele"], scores)
    return scores


@task(name="Prédiction")
def predire(sauvegarde, data, n=5):
    """Prédit le statut des n premiers profils du jeu de test."""
    predictions = sauvegarde["modele"].predict(data["X_test"].head(n))
    for vrai, pred in zip(data["y_test"].head(n), predictions):
        print(
            f"Vrai : {sauvegarde['classes'][vrai]:<12} | "
            f"Prédit : {sauvegarde['classes'][pred]}"
        )


@task(name="Lancement de l'API")
def lancer_api():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )


@task(name="Lancement de MLflow")
def lancer_mlflow():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            MLFLOW_URI,
            "--host",
            "127.0.0.1",
            "--port",
            "5000",
        ],
        check=True,
    )


@task(name="Récupération du modèle MLflow")
def recuperer_artefacts():
    print("Modèle récupéré :", recuperer_modele(MODELE, ARTEFACTS))


@task(name="Construction de l'image Docker")
def construire_image():
    executer(["docker", "build", "-q", "-t", IMAGE, "."])


@task(name="Push de l'image sur Docker Hub")
def pousser_image():
    executer(["docker", "tag", IMAGE, IMAGE_HUB])
    executer(["docker", "push", "-q", IMAGE_HUB])


@task(name="Lancement du conteneur")
def lancer_conteneur():
    executer(["docker", "rm", "-f", CONTENEUR])
    executer(["docker", "run", "-d", "--name", CONTENEUR, "-p", "8000:8000", IMAGE_HUB])


# ----------------------------------------------------------------- flows
@flow(name="install", log_prints=True)
def flow_install():
    installer_dependances()


@flow(name="code", log_prints=True)
def flow_code():
    formatage_code()
    qualite_code()
    securite_code()
    tests_unitaires()


@flow(name="train", log_prints=True)
def flow_train():
    data = preparer_donnees()
    model = entrainer_modele(data)
    sauvegarder_modele(model, data)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    data = joblib.load(DONNEES_PREPAREES)
    sauvegarde = charger_modele()
    evaluer_modele(sauvegarde, data)
    predire(sauvegarde, data)


@flow(name="all", log_prints=True)
def flow_all():
    installer_dependances()
    flow_code()
    data = preparer_donnees()
    model = entrainer_modele(data)
    sauvegarder_modele(model, data)
    sauvegarde = charger_modele()
    evaluer_modele(sauvegarde, data)
    predire(sauvegarde, data)


@flow(name="api", log_prints=True)
def flow_api():
    lancer_api()


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    lancer_mlflow()


@flow(name="cd", log_prints=True)
def flow_cd():
    recuperer_artefacts()
    construire_image()
    pousser_image()
    lancer_conteneur()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "cd": flow_cd,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Tâche 5")
    parser.add_argument("--flow", choices=FLOWS.keys(), required=True)
    args = parser.parse_args()
    FLOWS[args.flow]()
