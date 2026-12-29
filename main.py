"""
main.py - Exécution du pipeline de la Tâche 5 via des arguments CLI.

    python main.py --prepare    # préparer et sauvegarder les données
    python main.py --train      # entraîner et sauvegarder le modèle
    python main.py --evaluate   # évaluer le modèle sauvegardé
    python main.py --all        # tout enchaîner
"""

import argparse
import os

import joblib

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DONNEES_PREPAREES = "donnees_preparees.joblib"
MODELE = "task5_modele_statut.joblib"


def etape_prepare():
    print("=== Préparation des données ===")
    data = prepare_data()
    joblib.dump(data, DONNEES_PREPAREES)
    print("X_train :", data["X_train"].shape, "| X_test :", data["X_test"].shape)
    print("Variables sélectionnées :", len(data["features"]))
    print("Données sauvegardées :", DONNEES_PREPAREES, "\n")


def charger_donnees():
    if not os.path.exists(DONNEES_PREPAREES):
        etape_prepare()
    return joblib.load(DONNEES_PREPAREES)


def etape_train():
    data = charger_donnees()
    print("=== Entraînement (Random Forest) ===")
    model = train_model(data["X_train"], data["y_train"], data["w_train"])
    save_model(
        model,
        MODELE,
        scaler=data["scaler"],
        features=data["features"],
        classes=data["classes"],
    )
    print("Modèle sauvegardé :", MODELE, "\n")


def etape_evaluate():
    data = charger_donnees()
    print("=== Évaluation ===")
    sauvegarde = load_model(MODELE)
    scores = evaluate_model(
        sauvegarde["modele"], data["X_test"], data["y_test"], sauvegarde["classes"]
    )
    for nom in ["f1_macro", "accuracy", "balanced_accuracy", "roc_auc_ovr"]:
        print(f"{nom:<18}: {scores[nom]:.3f}")
    print("\n" + scores["report"])
    print("Matrice de confusion (lignes = vraies classes) :")
    print(scores["confusion_matrix"])


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Tâche 5")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument("--train", action="store_true", help="entraîner le modèle")
    parser.add_argument("--evaluate", action="store_true", help="évaluer le modèle")
    parser.add_argument("--all", action="store_true", help="toutes les étapes")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.all):
        parser.print_help()
    if args.prepare or args.all:
        etape_prepare()
    if args.train or args.all:
        etape_train()
    if args.evaluate or args.all:
        etape_evaluate()


if __name__ == "__main__":
    main()
