"""Entraînement et évaluation du CNN de classification (repris de CNN.ipynb)."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from mammo.data.datasets import MammoDataset


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(X_train, y_train, X_test, y_test, batch_size=32, transform=None):

    train_dataset = MammoDataset(X_train, labels=y_train, transform=transform)
    test_dataset = MammoDataset(X_test, labels=y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def train_cnn(model, train_loader, epochs=20, lr=0.001, device=None):

    # Correction : le modèle et les batchs sont envoyés sur le GPU s'il existe
    device = device or get_device()
    model.to(device)

    # Correction : BCEWithLogitsLoss (le modèle renvoie des logits, plus de Sigmoid)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"loss": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch.unsqueeze(1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        history["loss"].append(running_loss / len(train_loader))
        print(f"Epoch {epoch+1}/{epochs}", history["loss"][-1])

    return history


def evaluate_cnn(model, test_loader, threshold=0.5, device=None):
    """Renvoie (truths, predictions, probas) en numpy."""

    device = device or get_device()
    model.to(device)
    model.eval()

    probas = []
    truths = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            outputs = torch.sigmoid(model(X_batch.to(device)))
            # Correction : view(-1) au lieu de squeeze() -> un batch d'une seule
            # image donnait un scalaire et faisait planter extend().
            probas.extend(outputs.view(-1).cpu().numpy())
            truths.extend(y_batch.numpy())

    probas = np.array(probas)
    truths = np.array(truths).astype(int)
    predictions = (probas >= threshold).astype(int)

    return truths, predictions, probas
