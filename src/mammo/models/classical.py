"""Baselines scikit-learn : LogisticRegression, RandomForest, SVM
(repris de modèles_différents.ipynb)."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mammo.evaluation.metrics import auc_scores, scores


def build_logreg(C=1.0, class_weight=None, random_state=42):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, penalty="l2", solver="liblinear",
                                     C=C, class_weight=class_weight, random_state=random_state))
    ])


def build_random_forest(n_estimators=200, max_depth=None, random_state=42):

    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  random_state=random_state, n_jobs=-1)


def build_svm(C=1, gamma="scale"):

    # Correction : StandardScaler ajouté, comme pour la régression logistique
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=C, gamma=gamma))
    ])


def tune_logreg(X_train, y_train, scoring="f1", n_iter=10, random_state=42, verbose=2):
    """Recherche aléatoire des hyperparamètres de la régression logistique.

    Corrections :
    - cv utilise bien le StratifiedKFold(shuffle=True) (avant : cv=3 alors que
      l'objet `cv` était créé mais jamais utilisé) ;
    - scoring="f1" par défaut : optimiser le recall seul favorise un modèle
      qui prédit "cancer" partout (recall = 1, precision nulle).
    """

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=random_state
    )

    search = RandomizedSearchCV(
        estimator=build_logreg(random_state=random_state),
        param_distributions={
            "model__C": np.logspace(-3, 2, 20),
            "model__class_weight": [None, "balanced"]
        },
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        verbose=verbose
    )

    search.fit(X_train, y_train)

    return search


def scores_modele(modele, X, y):
    """Scores au seuil par défaut du modèle + AUC, qui ne dépend pas du seuil
    (probabilités, ou decision_function pour le SVM qui n'a pas de predict_proba)."""

    if hasattr(modele, "predict_proba"):
        score = modele.predict_proba(X)[:, 1]
    else:
        score = modele.decision_function(X)

    return {**scores(y, modele.predict(X)), **auc_scores(y, score)}


def compare_models(X_train, y_train, X_val, y_val, modeles=None):
    """Entraîne chaque modèle et renvoie {nom: scores sur la validation}."""

    if modeles is None:
        modeles = {
            "LogisticRegression": build_logreg(),
            "RandomForest": build_random_forest(),
            "SVM": build_svm(),
        }

    resultats = {}

    for nom, modele in modeles.items():

        modele.fit(X_train, y_train)

        resultats[nom] = scores_modele(modele, X_val, y_val)

    return resultats
