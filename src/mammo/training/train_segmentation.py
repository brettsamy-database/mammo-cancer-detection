"""Entraînement du U-Net (tâche 2 : localisation via les masques)."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from mammo.data.datasets import MammoDataset
from mammo.evaluation.metrics import dice_score, iou_score
from mammo.training.train_classifier import get_device


def make_seg_loaders(X_train, m_train, X_test, m_test, batch_size=16, transform=None):

    train_dataset = MammoDataset(X_train, masks=m_train, target="mask", transform=transform)
    test_dataset = MammoDataset(X_test, masks=m_test, target="mask")

    return (DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(test_dataset, batch_size=batch_size, shuffle=False))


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


def train_unet(model, train_loader, epochs=20, lr=0.001, device=None):

    device = device or get_device()
    model.to(device)

    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"loss": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for X_batch, m_batch in train_loader:

            X_batch, m_batch = X_batch.to(device), m_batch.to(device)

            optimizer.zero_grad()
            loss = criterion(model(X_batch), m_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        history["loss"].append(running_loss / len(train_loader))
        print(f"Epoch {epoch+1}/{epochs}", history["loss"][-1])

    return history


def evaluate_unet(model, test_loader, threshold=0.5, device=None):
    """Dice et IoU moyens, calculés seulement sur les images qui ont une lésion."""

    device = device or get_device()
    model.to(device)
    model.eval()

    dices, ious = [], []

    with torch.no_grad():
        for X_batch, m_batch in test_loader:

            pred = (torch.sigmoid(model(X_batch.to(device))) >= threshold).cpu().numpy()
            true = m_batch.numpy() > 0.5

            for p, t in zip(pred, true):
                if t.any():
                    dices.append(dice_score(p, t))
                    ious.append(iou_score(p, t))

    return {"Dice": float(np.mean(dices)) if dices else float("nan"),
            "IoU": float(np.mean(ious)) if ious else float("nan")}
