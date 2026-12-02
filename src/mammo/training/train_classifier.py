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


def train_cnn(model, train_loader, val_loader, epochs=50, lr=0.001, patience=5, device=None):
    """BCEWithLogitsLoss (le modèle renvoie des logits) ; AUC suivie sur la validation."""

    bce = nn.BCEWithLogitsLoss()

    def criterion(logits, y):
        return bce(logits.view(-1), y)

    def val_auc(model, loader, device):
        truths, probas = predict_proba(model, loader, device)
        return roc_auc_score(truths, probas)

    return fit(model, train_loader, val_loader, criterion, val_auc, epochs, lr, patience, device)
