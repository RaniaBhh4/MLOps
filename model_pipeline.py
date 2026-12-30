import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

COLONNES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

TARGET = "statut"

STATUTS = {
    "Private": "Privé",
    "Federal-gov": "Public",
    "State-gov": "Public",
    "Local-gov": "Public",
    "Self-emp-not-inc": "Indépendant",
    "Self-emp-inc": "Indépendant",
}


def load_data(train_path, test_path):
    df_train = pd.read_csv(
        train_path, header=None, names=COLONNES, skipinitialspace=True, na_values="?"
    )
    df_test = pd.read_csv(
        test_path,
        header=None,
        names=COLONNES,
        skipinitialspace=True,
        na_values="?",
        skiprows=1,
    )

    df_test["income"] = df_test["income"].str.rstrip(".")
    return pd.concat([df_train, df_test], ignore_index=True)


def clean_data(df):
    """Supprime les doublons, crée la cible `statut` et supprime `native-country`."""
    # 1) Doublons
    df = df.drop_duplicates().reset_index(drop=True)
    # 2) Cible : regroupement de workclass en 3 statuts
    df[TARGET] = df["workclass"].map(STATUTS)
    # Lignes sans statut exploitable (Without-pay, Never-worked, ?) supprimées
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    # 3) Seule colonne avec des valeurs manquantes restantes : on la supprime
    df = df.drop(columns=["native-country"])
    return df


# Conversion du rang education-num en nombre réel d'années d'études
ANNEES_ETUDES = {
    1: 1,
    2: 4,
    3: 6,
    4: 8,
    5: 9,
    6: 10,
    7: 11,
    8: 12,
    9: 12,
    10: 13,
    11: 14,
    12: 14,
    13: 16,
    14: 18,
    15: 19,
    16: 21,
}


def create_features(df):
    """Crée annees_etudes, diplome_professionnel et horaires_atypiques."""
    df = df.copy()
    df["annees_etudes"] = df["education-num"].map(ANNEES_ETUDES)
    df["diplome_professionnel"] = (
        df["education"].isin(["Prof-school", "Assoc-voc"]).astype(int)
    )
    df["horaires_atypiques"] = (
        (df["hours-per-week"] > 50) | (df["hours-per-week"] < 20)
    ).astype(int)
    return df


# Variables supprimées (fuite de cible, redondance, attributs sensibles)
A_SUPPRIMER = [
    "workclass",
    "education",
    "education-num",
    "income",
    "capital-gain",
    "sex",
    "race",
    "fnlwgt",
]


def encode_data(df):
    """Supprime les variables inutiles, encode les nominales en one-hot
    et la cible avec un LabelEncoder. Retourne (df, encoder)."""
    df = df.drop(columns=A_SUPPRIMER)
    df = pd.get_dummies(
        df, columns=["occupation", "marital-status", "relationship"], dtype=int
    )
    encoder = LabelEncoder()
    df[TARGET] = encoder.fit_transform(df[TARGET])
    return df, encoder


VARIABLES_CREEES = ["annees_etudes", "diplome_professionnel", "horaires_atypiques"]
CORRELATION_THRESHOLD = 0.05


def select_features(df, encoder, threshold=CORRELATION_THRESHOLD):
    """Garde les variables dont |corrélation| > threshold avec au moins
    une classe. Les variables créées sont toujours conservées."""
    features = [c for c in df.columns if c != TARGET]
    # Une colonne 0/1 par classe (1 = appartient à la classe)
    indicateurs = pd.get_dummies(
        df[TARGET].map(dict(enumerate(encoder.classes_)))
    ).astype(int)
    corr_classes = pd.DataFrame(
        {
            classe: df[features].corrwith(indicateurs[classe])
            for classe in indicateurs.columns
        }
    )
    score = corr_classes.abs().max(axis=1).sort_values(ascending=False)
    selected = score[score > threshold].index.tolist()
    for col in VARIABLES_CREEES:
        if col not in selected:
            selected.append(col)
    return selected


def prepare_data(
    train_path="adult.data.csv",
    test_path="adult.test.csv",
    test_size=0.2,
    random_state=42,
):
    """Charge, prétraite, découpe et normalise les données.

    Retourne un dictionnaire : X_train, X_test, y_train, y_test,
    w_train (poids par ligne), class_weights, scaler, features, classes.
    """
    # 1) Enchaînement des étapes de préparation
    df = load_data(train_path, test_path)
    df = clean_data(df)
    df = create_features(df)
    df, encoder = encode_data(df)
    features = select_features(df, encoder)

    # 2) Découpage stratifié entraînement / test
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 3) Normalisation ajustée sur l'entraînement uniquement
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train), columns=features, index=X_train.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test), columns=features, index=X_test.index
    )

    # 4) Poids de classe calculés sur l'entraînement uniquement
    poids = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), poids))
    w_train = y_train.map(class_weights)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "w_train": w_train,
        "class_weights": class_weights,
        "scaler": scaler,
        "features": features,
        "classes": list(encoder.classes_),
    }


def train_model(
    X_train,
    y_train,
    sample_weight=None,
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
):
    """Entraîne le Random Forest (modèle retenu) avec les poids de classe."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model


def evaluate_model(model, X_test, y_test, classes=None):
    """Évalue le modèle sur le test. Retourne un dictionnaire de métriques."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    return {
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "roc_auc_ovr": roc_auc_score(y_test, y_proba, multi_class="ovr"),
        "report": classification_report(
            y_test, y_pred, target_names=classes, digits=3, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def save_model(
    model, path="task5_modele_statut.joblib", scaler=None, features=None, classes=None
):
    """Sauvegarde le modèle avec le scaler, les variables et les classes."""
    joblib.dump(
        {"modele": model, "scaler": scaler, "variables": features, "classes": classes},
        path,
    )
    return path


def load_model(path="task5_modele_statut.joblib"):
    """Charge un modèle sauvegardé (dictionnaire modele/scaler/variables/classes)."""
    return joblib.load(path)


MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIENCE = "statut_professionnel"
RAPPORT = "rapport_classification.txt"


def configurer_mlflow():
    """Configure le stockage et l'expérience MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIENCE)


def suivre_entrainement(model):
    """Enregistre les hyperparamètres et le modèle dans MLflow."""
    configurer_mlflow()
    with mlflow.start_run(run_name="random_forest") as run:
        for nom in ["n_estimators", "max_depth", "min_samples_leaf", "random_state"]:
            mlflow.log_param(nom, model.get_params()[nom])
        mlflow.sklearn.log_model(
            model,
            name="modele",
            pip_requirements="requirements.txt",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    model.run_id = run.info.run_id


def suivre_evaluation(model, scores):
    """Enregistre les métriques et le rapport dans MLflow."""
    configurer_mlflow()
    with mlflow.start_run(run_id=getattr(model, "run_id", None)):
        for nom in ["f1_macro", "accuracy", "balanced_accuracy", "roc_auc_ovr"]:
            mlflow.log_metric(nom, scores[nom])
        with open(RAPPORT, "w", encoding="utf-8") as fichier:
            fichier.write(scores["report"])
        mlflow.log_artifact(RAPPORT)


def suivre_modele(model, path):
    """Enregistre le fichier du modèle comme artefact MLflow."""
    configurer_mlflow()
    with mlflow.start_run(run_id=getattr(model, "run_id", None)):
        mlflow.log_artifact(path)


def recuperer_modele(path, dossier):
    """Télécharge le modèle du dernier run MLflow."""
    configurer_mlflow()
    runs = mlflow.search_runs(max_results=1, output_format="list")
    if not runs:
        raise RuntimeError("Aucun run MLflow : lancer d'abord le flow train")
    return mlflow.artifacts.download_artifacts(
        run_id=runs[0].info.run_id, artifact_path=path, dst_path=dossier
    )


VALEURS = {
    "education": [
        "Preschool",
        "1st-4th",
        "5th-6th",
        "7th-8th",
        "9th",
        "10th",
        "11th",
        "12th",
        "HS-grad",
        "Some-college",
        "Assoc-voc",
        "Assoc-acdm",
        "Bachelors",
        "Masters",
        "Prof-school",
        "Doctorate",
    ],
    "occupation": [
        "Adm-clerical",
        "Armed-Forces",
        "Craft-repair",
        "Exec-managerial",
        "Farming-fishing",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Other-service",
        "Priv-house-serv",
        "Prof-specialty",
        "Protective-serv",
        "Sales",
        "Tech-support",
        "Transport-moving",
    ],
    "marital-status": [
        "Divorced",
        "Married-AF-spouse",
        "Married-civ-spouse",
        "Married-spouse-absent",
        "Never-married",
        "Separated",
        "Widowed",
    ],
    "relationship": [
        "Husband",
        "Not-in-family",
        "Other-relative",
        "Own-child",
        "Unmarried",
        "Wife",
    ],
}


def predict(sauvegarde, profil):
    """Prédit le statut professionnel d'un profil."""
    for colonne, valeurs in VALEURS.items():
        if profil[colonne] not in valeurs:
            raise ValueError(
                f"{colonne} invalide : {profil[colonne]}. Valeurs possibles : {valeurs}"
            )

    df = pd.DataFrame([profil])
    df["education-num"] = VALEURS["education"].index(profil["education"]) + 1
    df = create_features(df)
    df = pd.get_dummies(
        df, columns=["occupation", "marital-status", "relationship"], dtype=int
    )
    variables = sauvegarde["variables"]
    X = df.reindex(columns=variables, fill_value=0)
    X = pd.DataFrame(sauvegarde["scaler"].transform(X), columns=variables)

    probas = sauvegarde["modele"].predict_proba(X)[0]
    classes = sauvegarde["classes"]
    return {
        "statut": classes[int(probas.argmax())],
        "probabilites": {c: round(float(p), 3) for c, p in zip(classes, probas)},
    }
