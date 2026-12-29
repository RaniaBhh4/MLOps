"""Tests unitaires des fonctions de model_pipeline.py."""

import pandas as pd

from model_pipeline import clean_data, create_features, train_model


def test_create_features():
    df = pd.DataFrame({"education-num": [13, 15],
                       "education": ["Bachelors", "Prof-school"],
                       "hours-per-week": [40, 60]})
    resultat = create_features(df)
    assert list(resultat["annees_etudes"]) == [16, 19]
    assert list(resultat["diplome_professionnel"]) == [0, 1]
    assert list(resultat["horaires_atypiques"]) == [0, 1]


def test_clean_data_cree_la_cible():
    df = pd.DataFrame({"workclass": ["Private", "State-gov", "Self-emp-inc", "Never-worked"],
                       "native-country": ["US", None, "US", "US"]})
    resultat = clean_data(df)
    assert list(resultat["statut"]) == ["Privé", "Public", "Indépendant"]
    assert "native-country" not in resultat.columns


def test_train_model_predit_les_classes():
    X = pd.DataFrame({"a": [0, 1, 0, 1, 0, 1], "b": [1, 1, 0, 0, 1, 0]})
    y = pd.Series([0, 1, 0, 1, 0, 1])
    model = train_model(X, y, n_estimators=5)
    assert set(model.predict(X)) <= {0, 1}
