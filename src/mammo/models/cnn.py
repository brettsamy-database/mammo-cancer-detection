"""CNN de classification (tâche 1), repris de CNN.ipynb."""

import torch
import torch.nn as nn


class CancerCNN(nn.Module):

    def __init__(self, img_size=128, dropout=0.3):

        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2))

        # Correction : la taille d'entrée de la couche dense était codée en dur
        # (32 * 32 * 32, valable seulement pour des images 128x128).
        n_features = 32 * (img_size // 4) * (img_size // 4)

        # Correction : plus de Sigmoid à la fin. Le modèle renvoie des logits et
        # on utilise BCEWithLogitsLoss (plus stable numériquement que Sigmoid + BCELoss).
        self.fc = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, x):

        x = self.conv(x)
        x = x.view(x.size(0), -1)

        return self.fc(x)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self(x))
