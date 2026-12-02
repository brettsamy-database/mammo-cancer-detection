import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mammo.evaluation.error_analysis import erreurs_par_groupe
from mammo.evaluation.metrics import (auc_scores, intervalle_bootstrap, rapport_classification,
                                      scores_au_seuil, seuil_pour_recall)


def _scores_bruites(n=500, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, np.clip(0.3 * y + 0.7 * rng.random(n), 0, 1)


def test_seuil_pour_recall_atteint_la_cible_au_plus_haut_seuil():
    y, p = _scores_bruites()

    for cible in (0.8, 0.9, 0.95, 1.0):
        s = seuil_pour_recall(y, p, cible)
        assert scores_au_seuil(y, p, s)["Recall"] >= cible
        # le score suivant au-dessus ne suffit plus : on ne perd pas de spécificité pour rien
        au_dessus = p[p > s]
        if len(au_dessus):
            assert scores_au_seuil(y, p, au_dessus.min())["Recall"] < cible


def test_auc_parfaite_et_intervalle_bootstrap():
    y = np.array([0] * 50 + [1] * 50)
    p = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    assert auc_scores(y, p)["ROC_AUC"] == 1.0

    p_bruite = np.clip(p + np.random.default_rng(1).normal(0, 0.3, 100), 0, 1)
    bas, haut = intervalle_bootstrap(y, p_bruite, roc_auc_score, n_boot=300)
    assert bas <= roc_auc_score(y, p_bruite) <= haut
    assert haut - bas < 0.3


def test_rapport_classification():
    y, p = _scores_bruites()
    rapport = rapport_classification(y, p, seuil=0.5, n_boot=100)

    assert rapport["Threshold"] == 0.5
    for nom in ("ROC_AUC", "PR_AUC", "Recall", "Specificity", "Precision"):
        bas, haut = rapport[nom]["ci95"]
        assert bas <= rapport[nom]["value"] <= haut


def test_erreurs_par_groupe():
    df = pd.DataFrame({
        "lesion_type": ["mass", "mass", "calcifications", "none", "none", "none"],
        "hard_negative": [False, False, False, True, False, False],
        "benign_calcifications": [False] * 6,
        "lesion_contrast": [30.0, 10.0, 50.0, 0.0, 0.0, 0.0],
    })
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 0, 1, 1, 0, 0]

    t = erreurs_par_groupe(df, y_true, y_pred).set_index("groupe")["valeur"]

    assert t["lésion : mass"] == 0.5
    assert t["lésion : calcifications"] == 1.0
    assert t["saine : faux nodule"] == 1.0
    assert t["saine : rien de trompeur"] == 0.0
    assert abs(t["toutes les images saines"] - 1 / 3) < 1e-3
