"""Métriques de classification et de localisation."""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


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
