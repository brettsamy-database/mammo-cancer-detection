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
def evaluate_unet(model, loader, threshold=0.5, device=None, top_k=3):
    """Dice et IoU moyens sur les images qui ont une lésion, taux de fausses alertes (part des
    images saines où le modèle prédit au moins un pixel de lésion), et DÉTECTION :

    - Detection : part des lésions (composantes du vrai masque) touchées par au moins une des
      top_k zones les plus probables. C'est ce qui compte pour le pipeline U-Net + patch : la
      zone doit tomber sur la lésion, son contour exact importe peu ;
    - Fausses_zones_par_image : zones au-dessus du seuil (toutes, pas seulement top_k) qui ne
      touchent aucune lésion.
    """

    from scipy import ndimage as ndi

    from mammo.evaluation.pipeline import lesions_touchees, zones_candidates

    device = device or get_device()
    model.to(device)
    model.eval()

    dices, ious, alertes = [], [], []
    n_lesions = n_touchees = n_fausses = n_images = 0

    for X_batch, m_batch in loader:

        cartes = torch.sigmoid(model(X_batch.to(device))).float().cpu().numpy()[:, 0]
        true = m_batch.numpy()[:, 0] > 0.5

        for carte, t in zip(cartes, true):
            p = carte >= threshold
            n_images += 1
            if t.any():
                dices.append(dice_score(p, t))
                ious.append(iou_score(p, t))
                n, k = lesions_touchees(t, zones_candidates(carte, threshold, top_k))
                n_lesions, n_touchees = n_lesions + n, n_touchees + k
            else:
                alertes.append(p.any())

            etiquettes, nz = ndi.label(p)
            for sl, i in zip(ndi.find_objects(etiquettes), range(1, nz + 1)):
                if not t[sl][etiquettes[sl] == i].any():
                    n_fausses += 1

    return {"Dice": _moyenne(dices), "IoU": _moyenne(ious), "Fausses_alertes_saines": _moyenne(alertes),
            "Detection": n_touchees / n_lesions if n_lesions else float("nan"),
            "Fausses_zones_par_image": n_fausses / max(n_images, 1)}


def train_unet(model, train_loader, val_loader, epochs=50, lr=0.001, patience=5, threshold=0.5,
               device=None, metrique="Dice", top_k=3, **fit_kwargs):
    """Loss Dice + BCE ; métrique suivie sur la validation : "Dice" ou "Detection" (part des
    lésions touchées par les top_k zones les plus probables). Les fausses zones par image sont
    affichées à chaque epoch."""

    def val_metric(model, loader, device):
        r = evaluate_unet(model, loader, threshold, device, top_k)
        print(f"    Dice {r['Dice']:.3f}  détection (top {top_k}) {r['Detection']:.3f}  "
              f"fausses zones / image {r['Fausses_zones_par_image']:.2f}")
        return r[metrique]

    return fit(model, train_loader, val_loader, DiceBCELoss(), val_metric, epochs, lr, patience, device,
               **fit_kwargs)
