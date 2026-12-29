"""
deploiement_prefect.py - Planification du pipeline ML (Tâche 5) avec Prefect.

    python deploiement_prefect.py

Le serveur Prefect doit être lancé avant (prefect server start).
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

FUSEAU = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02h00
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=FUSEAU),
            tags=["mlops", "full-pipeline"],
        ),
        # Vérification du code : tous les jours à 01h00
        flow_code.to_deployment(
            name="ml-pipeline-code",
            schedule=Cron("0 1 * * *", timezone=FUSEAU),
            tags=["mlops", "code"],
        ),
        # Déploiements sans planification : lancement manuel
        flow_train.to_deployment(name="ml-pipeline-train", tags=["mlops", "train"]),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
    )
