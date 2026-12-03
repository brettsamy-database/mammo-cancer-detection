"""Entraînement et évaluation du CNN de classification."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from mammo.data.datasets import MammoDataset
from mammo.training.loop import fit, get_device


def make_loader(X, y, batch_size=32, shuffle=False, transform=None):

    return DataLoader(MammoDataset(X, labels=y, transform=transform),
                      batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_proba(model, loader, device=None):
    """Renvoie (vérités, probabilités de cancer) en numpy, dans l'ordre du loader."""

    device = device or get_device()
    model.to(device)
    model.eval()

    truths, probas = [], []

    for X_batch, y_batch in loader:
        # view(-1) et pas squeeze() : un batch d'une seule image doit rester un vecteur
        probas.append(torch.sigmoid(model(X_batch.to(device))).view(-1).cpu().numpy())
        truths.append(y_batch.numpy())

    return np.concatenate(truths).astype(int), np.concatenate(probas)


def train_cnn(model, train_loader, val_loader, epochs=50, lr=0.001, patience=5, device=None,
              **fit_kwargs):
    """BCEWithLogitsLoss (le modèle renvoie des logits) ; AUC suivie sur la validation."""

    bce = nn.BCEWithLogitsLoss()

    def criterion(logits, y):
        return bce(logits.view(-1), y)

    def val_auc(model, loader, device):
        truths, probas = predict_proba(model, loader, device)
        return roc_auc_score(truths, probas)

    return fit(model, train_loader, val_loader, criterion, val_auc, epochs, lr, patience, device,
               **fit_kwargs)


@torch.no_grad()
def predict_proba_mc(model, loader, n_passes=30, device=None):
    """MC Dropout : n_passes prédictions par image avec le dropout ACTIF (le reste du réseau en
    mode évaluation, BatchNorm compris). Renvoie (vérités, probabilité moyenne, écart-type) :
    la moyenne est une prédiction plus stable, l'écart-type une mesure d'incertitude."""

    device = device or get_device()
    model.to(device)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    truths, moyennes, ecarts = [], [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        p = torch.stack([torch.sigmoid(model(X_batch)).view(-1) for _ in range(n_passes)])
        moyennes.append(p.mean(0).cpu().numpy())
        ecarts.append(p.std(0).cpu().numpy())
        truths.append(y_batch.numpy())

    model.eval()
    return np.concatenate(truths).astype(int), np.concatenate(moyennes), np.concatenate(ecarts)
