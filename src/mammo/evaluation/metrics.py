"""Métriques de classification et de localisation."""

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)


def scores(y_true, y_pred):

    # zero_division=0 : pas de warning si le modèle ne prédit jamais la classe 1
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def afficher_scores(y_true, y_pred):

    res = scores(y_true, y_pred)

    print("Accuracy :", res["Accuracy"])
    print("Precision:", res["Precision"])
    print("Recall   :", res["Recall"])
    print("F1-score :", res["F1"])

    print("\nConfusion matrix")
    print(confusion_matrix(y_true, y_pred))

    return res


def auc_scores(y_true, probas):
    """Métriques sans seuil : aires sous la courbe ROC et sous la courbe précision-rappel."""

    return {
        "ROC_AUC": float(roc_auc_score(y_true, probas)),
        "PR_AUC": float(average_precision_score(y_true, probas)),
    }


def seuil_pour_recall(y_true, probas, recall_cible=0.95):
    """Seuil le plus haut qui atteint au moins recall_cible, donc la meilleure spécificité
    possible à cette sensibilité. À choisir sur la validation, puis à garder tel quel pour le test."""

    _, tpr, seuils = roc_curve(y_true, probas, drop_intermediate=False)

    return float(seuils[np.argmax(tpr >= recall_cible)])


def _ratio(a, b):
    return float(a / b) if b else float("nan")


def scores_au_seuil(y_true, probas, seuil):
    """Sensibilité (rappel), spécificité, précision et F1 quand on prédit cancer si proba >= seuil."""

    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(probas) >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "Threshold": float(seuil),
        "Recall": _ratio(tp, tp + fn),
        "Specificity": _ratio(tn, tn + fp),
        "Precision": _ratio(tp, tp + fp),
        "F1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def intervalle_bootstrap(y_true, probas, metrique, n_boot=2000, alpha=0.05, seed=0):
    """Intervalle de confiance (percentiles) de metrique(y_true, probas), en rééchantillonnant
    les images avec remise."""

    rng = np.random.default_rng(seed)
    y_true, probas = np.asarray(y_true), np.asarray(probas)
    valeurs = []

    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():  # une seule classe tirée : métrique non définie
            continue
        valeurs.append(metrique(y_true[idx], probas[idx]))

    bas, haut = np.nanpercentile(valeurs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return float(bas), float(haut)


def rapport_classification(y_true, probas, seuil, n_boot=2000):
    """AUC, puis sensibilité / spécificité / précision au seuil donné, chacune avec son IC à 95 %."""

    def au_seuil(nom):
        return lambda y, p: scores_au_seuil(y, p, seuil)[nom]

    metriques = {
        "ROC_AUC": roc_auc_score,
        "PR_AUC": average_precision_score,
        "Recall": au_seuil("Recall"),
        "Specificity": au_seuil("Specificity"),
        "Precision": au_seuil("Precision"),
    }

    rapport = {"Threshold": float(seuil)}
    for nom, f in metriques.items():
        bas, haut = intervalle_bootstrap(y_true, probas, f, n_boot=n_boot)
        rapport[nom] = {"value": float(f(y_true, probas)), "ci95": [bas, haut]}

    return rapport


def afficher_rapport(rapport):

    print(f"Seuil (choisi sur la validation) : {rapport['Threshold']:.4f}")

    for nom, r in rapport.items():
        if nom != "Threshold":
            bas, haut = r["ci95"]
            print(f"{nom:<12} {r['value']:.3f}   IC 95 % [{bas:.3f} ; {haut:.3f}]")


def dice_score(pred_mask, true_mask, eps=1e-7):
    """Dice entre deux masques binaires (numpy ou tensors convertibles)."""

    pred = np.asarray(pred_mask).astype(bool)
    true = np.asarray(true_mask).astype(bool)

    inter = np.logical_and(pred, true).sum()

    return (2 * inter + eps) / (pred.sum() + true.sum() + eps)


def iou_score(pred_mask, true_mask, eps=1e-7):

    pred = np.asarray(pred_mask).astype(bool)
    true = np.asarray(true_mask).astype(bool)

    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()

    return (inter + eps) / (union + eps)
