"""CNN de classification (tâche 1), repris de CNN.ipynb puis approfondi.

Version 1 (CNN.ipynb) : 2 convolutions 16 / 32 canaux + couche dense sur la carte aplatie.
Elle plafonnait à AUC 0.69, moins qu'un gradient boosting sur 4 indices faits main (0.76).

Version 2 (ici) :
- 4 blocs de deux convolutions 3x3 (32, 64, 128, 256 canaux) : champ récepteur ~ 46 px,
  assez pour voir une masse ENTIÈRE et le tissu autour (la v1 voyait ~ 10 px) ;
- BatchNorm après chaque convolution : entraînement plus stable, lr plus tolérant ;
- pooling global moyen + max à la fin, au lieu d'aplatir la carte : peu de paramètres
  (pas de couche dense de 2 millions de poids qui sur-apprend) et le max garde la trace
  d'une petite lésion, que la moyenne seule diluerait dans le tissu sain ;
- fonctionne pour toute taille d'image (synthétique 128, CBIS-DDSM 512...).
"""

import torch
import torch.nn as nn


def conv_bloc(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CancerCNN(nn.Module):

    def __init__(self, img_size=128, dropout=0.3, channels=(32, 64, 128, 256)):
        """img_size n'est plus nécessaire (pooling global) : gardé pour les anciens appels/configs."""

        super().__init__()

        blocs, prev = [], 1
        for ch in channels:
            blocs.append(conv_bloc(prev, ch))
            prev = ch
        self.conv = nn.Sequential(*blocs)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Le modèle renvoie des logits : BCEWithLogitsLoss à l'entraînement, sigmoid pour prédire
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * prev, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):

        x = self.conv(x)
        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1).flatten(1)

        return self.fc(x)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self(x))
