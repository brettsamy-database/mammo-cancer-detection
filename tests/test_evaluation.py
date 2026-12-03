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


def test_zones_candidates_et_lesions_touchees():
    import numpy as np
    from mammo.evaluation.pipeline import lesions_touchees, zones_candidates

    carte = np.zeros((64, 64))
    carte[10:20, 10:20] = 0.9   # zone forte
    carte[40:44, 40:44] = 0.6   # zone faible
    carte[50:52, 5:7] = 0.55    # 3e zone, coupée par top_k=2
    zones = zones_candidates(carte, seuil=0.5, top_k=2)
    assert [round(s, 2) for s, _ in zones] == [0.9, 0.6]
    assert zones[0][1] == (10, 20, 10, 20)

    vrai = np.zeros((64, 64))
    vrai[12:15, 12:15] = 255    # touchée par la zone forte
    vrai[30:33, 30:33] = 255    # ratée
    assert lesions_touchees(vrai, zones) == (2, 1)

    # carte vide : une zone quand même, autour du pixel le plus probable
    vide = np.zeros((64, 64))
    vide[33, 20] = 0.1
    (score, (h, b, g, d)), = zones_candidates(vide, seuil=0.5)
    assert h <= 33 < b and g <= 20 < d


def test_analyser_mammographie_formes_et_score_final():
    import numpy as np
    import torch
    from mammo.evaluation.pipeline import analyser_mammographie
    from mammo.models.pretrained import PretrainedClassifier
    from mammo.models.segmentation import PretrainedUNet

    torch.manual_seed(0)
    img = np.zeros((900, 600), dtype=np.uint8)
    img[100:800, 50:450] = 120          # le "sein" : la grande zone claire
    img[300:340, 200:240] = 220         # une "lesion"
    unet = PretrainedUNet("resnet18", pretrained=False)
    image, patch = (PretrainedClassifier("resnet18", pretrained=False) for _ in range(2))

    r = analyser_mammographie(img, unet, image, patch, "cpu", seuil=0.5, top_k=3, taille=128)
    assert r["img512"].shape == (128, 128) and r["carte"].shape == (128, 128)
    assert 1 <= len(r["zones"]) <= 3 and all(p.shape == (256, 256) for p in r["patchs"])
    assert abs(r["score_final"] - (r["score_image"] + r["score_pipeline"]) / 2) < 1e-6
    assert r["score_pipeline"] == max(p for _, _, p in r["zones"])
