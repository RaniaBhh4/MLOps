import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

DIPLOMES = {
    "Maternelle": "Preschool",
    "CP - CM1": "1st-4th",
    "CM2 - 6e": "5th-6th",
    "5e - 4e": "7th-8th",
    "3e": "9th",
    "Seconde": "10th",
    "Première": "11th",
    "Terminale sans diplôme": "12th",
    "Baccalauréat": "HS-grad",
    "Études supérieures sans diplôme": "Some-college",
    "Diplôme professionnel": "Assoc-voc",
    "Diplôme bac+2": "Assoc-acdm",
    "Licence": "Bachelors",
    "Master": "Masters",
    "École professionnelle": "Prof-school",
    "Doctorat": "Doctorate",
}
METIERS = {
    "Administratif": "Adm-clerical",
    "Agriculture et pêche": "Farming-fishing",
    "Armée": "Armed-Forces",
    "Artisanat et réparation": "Craft-repair",
    "Cadre et direction": "Exec-managerial",
    "Employé de maison": "Priv-house-serv",
    "Manutention": "Handlers-cleaners",
    "Opérateur de machine": "Machine-op-inspct",
    "Profession spécialisée": "Prof-specialty",
    "Sécurité et protection": "Protective-serv",
    "Services": "Other-service",
    "Support technique": "Tech-support",
    "Transport": "Transport-moving",
    "Vente": "Sales",
}
SITUATIONS = {
    "Célibataire": "Never-married",
    "Marié(e)": "Married-civ-spouse",
    "Marié(e) à un militaire": "Married-AF-spouse",
    "Marié(e), conjoint absent": "Married-spouse-absent",
    "Séparé(e)": "Separated",
    "Divorcé(e)": "Divorced",
    "Veuf ou veuve": "Widowed",
}
ROLES = {
    "Mari": "Husband",
    "Épouse": "Wife",
    "Enfant": "Own-child",
    "Hors famille": "Not-in-family",
    "Autre parent": "Other-relative",
    "Non marié(e)": "Unmarried",
}

st.set_page_config(page_title="Statut professionnel", page_icon="💼")
st.title("Prédiction du statut professionnel")

with st.form("profil"):
    gauche, droite = st.columns(2)
    age = gauche.slider("Âge", 17, 90, 45)
    heures = droite.slider("Heures par semaine", 1, 99, 40)
    diplome = gauche.selectbox("Diplôme", list(DIPLOMES), index=12)
    metier = droite.selectbox("Métier", list(METIERS), index=8)
    situation = gauche.selectbox("Situation familiale", list(SITUATIONS), index=1)
    role = droite.selectbox("Rôle dans la famille", list(ROLES))
    envoyer = st.form_submit_button("Prédire", type="primary")

if envoyer:
    profil = {
        "age": age,
        "education": DIPLOMES[diplome],
        "occupation": METIERS[metier],
        "marital_status": SITUATIONS[situation],
        "relationship": ROLES[role],
        "hours_per_week": heures,
    }
    try:
        reponse = requests.post(f"{API_URL}/predict", json=profil, timeout=30)
        reponse.raise_for_status()
    except requests.RequestException as erreur:
        st.error(f"Erreur de l'API : {erreur}")
    else:
        resultat = reponse.json()
        st.success(f"Statut prédit : {resultat['statut']}")
        for statut, proba in resultat["probabilites"].items():
            st.progress(proba, text=f"{statut} : {proba:.1%}")
