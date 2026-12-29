from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

MODEL_PATH = "task5_modele_statut.joblib"

app = FastAPI(title="API de prédiction du statut professionnel")


class Profil(BaseModel):
    age: int = Field(ge=17, le=90, examples=[45])
    education: str = Field(examples=["Bachelors"])
    occupation: str = Field(examples=["Prof-specialty"])
    marital_status: str = Field(examples=["Married-civ-spouse"])
    relationship: str = Field(examples=["Husband"])
    hours_per_week: int = Field(ge=1, le=99, examples=[40])


class Hyperparametres(BaseModel):
    n_estimators: int = Field(default=300, ge=10, le=1000)
    max_depth: int = Field(default=12, ge=1, le=50)
    min_samples_leaf: int = Field(default=5, ge=1, le=100)


@app.post("/predict")
def predire(profil: Profil):
    """Prédit le statut professionnel d'un profil."""
    try:
        sauvegarde = load_model(MODEL_PATH)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503, detail=f"Modèle introuvable : {MODEL_PATH}"
        )

    donnees = {
        "age": profil.age,
        "education": profil.education,
        "occupation": profil.occupation,
        "marital-status": profil.marital_status,
        "relationship": profil.relationship,
        "hours-per-week": profil.hours_per_week,
    }
    try:
        return predict(sauvegarde, donnees)
    except ValueError as erreur:
        raise HTTPException(status_code=400, detail=str(erreur))


@app.post("/retrain")
def reentrainer(params: Hyperparametres):
    """Réentraîne et sauvegarde le modèle avec de nouveaux hyperparamètres."""
    try:
        data = prepare_data()
        model = train_model(
            data["X_train"], data["y_train"], data["w_train"], **params.model_dump()
        )
        scores = evaluate_model(model, data["X_test"], data["y_test"], data["classes"])
        save_model(
            model,
            MODEL_PATH,
            scaler=data["scaler"],
            features=data["features"],
            classes=data["classes"],
        )
    except Exception as erreur:
        raise HTTPException(status_code=500, detail=str(erreur))

    return {
        "message": "Modèle réentraîné et sauvegardé",
        "hyperparametres": params.model_dump(),
        "f1_macro": round(float(scores["f1_macro"]), 3),
        "accuracy": round(float(scores["accuracy"]), 3),
    }
