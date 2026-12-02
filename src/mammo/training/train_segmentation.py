"""Entraînement du U-Net (tâche 2 : localisation via les masques)."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mammo.data.datasets import MammoDataset
from mammo.evaluation.metrics import dice_score, iou_score
from mammo.training.loop import fit, get_device


def make_seg_loader(X, masks, batch_size=16, shuffle=False, transform=None):

    return DataLoader(MammoDataset(X, masks=masks, target="mask", transform=transform),
                      batch_size=batch_size, shuffle=shuffle)


class DiceBCELoss(nn.Module):
    """BCE + (1 - Dice) : les lésions sont minuscules, la BCE seule pousse
    le modèle à tout prédire en fond."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, target, eps=1.0):
        proba = torch.sigmoid(logits)
        inter = (proba * target).sum(dim=(1, 2, 3))
        dice = (2 * inter + eps) / (proba.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)
        return self.bce(logits, target) + (1 - dice).mean()


def _moyenne(valeurs):
    return float(np.mean(valeurs)) if valeurs else float("nan")


@torch.no_grad()
def evaluate_unet(model, loader, threshold=0.5, device=None):
    """Dice et IoU moyens sur les images qui ont une lésion, et taux de fausses alertes :
    part des images saines où le modèle prédit au moins un pixel de lésion."""

    device = device or get_device()
    model.to(device)
    model.eval()

    dices, ious, alertes = [], [], []

    for X_batch, m_batch in loader:

        pred = (torch.sigmoid(model(X_batch.to(device))) >= threshold).cpu().numpy()
        true = m_batch.numpy() > 0.5

        for p, t in zip(pred, true):
            if t.any():
                dices.append(dice_score(p, t))
                ious.append(iou_score(p, t))
            else:
                alertes.append(p.any())

    return {"Dice": _moyenne(dices), "IoU": _moyenne(ious), "Fausses_alertes_saines": _moyenne(alertes)}


def train_unet(model, train_loader, val_loader, epochs=50, lr=0.001, patience=5, threshold=0.5,
               device=None):
    """Loss Dice + BCE ; Dice suivi sur la validation."""

    def val_dice(model, loader, device):
        return evaluate_unet(model, loader, threshold, device)["Dice"]

    return fit(model, train_loader, val_loader, DiceBCELoss(), val_dice, epochs, lr, patience, device)
