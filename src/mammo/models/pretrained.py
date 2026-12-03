"""Classifieur à partir d'un réseau pré-entraîné sur ImageNet (fine-tuning).

Pourquoi : sur CBIS-DDSM (~1900 mammographies d'entraînement), le CancerCNN entraîné de zéro
plafonne vers AUC 0.63 en validation. Un réseau pré-entraîné sait déjà détecter bords,
textures et formes sur des millions d'images : il reste à adapter ces filtres aux
mammographies, ce qui demande beaucoup moins de données.

Adaptations :
- les mammographies sont en niveaux de gris : le canal unique est répété 3 fois et normalisé
  avec la moyenne / l'écart-type d'ImageNet, DANS le modèle (rien à changer aux données) ;
- la dernière couche (1000 classes ImageNet) est remplacée par une sortie unique (logit),
  comme CancerCNN : même loss, mêmes scripts d'entraînement et d'évaluation ;
- pooling global des backbones torchvision : toute taille d'image fonctionne (512 ici).
"""

import torch
import torch.nn as nn
from torchvision import models

BACKBONES = {
    # nom : (constructeur, poids ImageNet, attribut de la tête de classification)
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
}


def degeler_groupes(groupes, n_groupes):
    """Dégel progressif (transfer learning en plusieurs temps) : seuls les n_groupes premiers
    groupes s'entraînent (de la tête vers les premières couches). Les BatchNorm des groupes
    gelés passent en mode évaluation, pour ne pas modifier leurs statistiques apprises sur
    ImageNet. À appeler après model.train(), à chaque epoch."""

    for i, groupe in enumerate(groupes):
        actif = i < n_groupes
        for module in groupe:
            for param in module.parameters():
                param.requires_grad = actif
            if not actif:
                for m in module.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()


class PretrainedClassifier(nn.Module):

    def __init__(self, backbone="resnet18", pretrained=True, dropout=0.3):

        super().__init__()

        if backbone not in BACKBONES:
            raise ValueError(f"backbone inconnu : {backbone} (choix : {', '.join(BACKBONES)})")

        constructeur, poids, tete = BACKBONES[backbone]
        self.net = constructeur(weights=poids if pretrained else None)

        if tete == "fc":
            n_features = self.net.fc.in_features
        else:
            n_features = self.net.classifier[-1].in_features
        setattr(self.net, tete, nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, 1)))

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def groupes(self):
        """Groupes de couches, de la tête (dégelée en premier) aux premières convolutions
        (dégelées en dernier : bords et textures, déjà utiles tels quels)."""

        n = self.net
        if isinstance(n, models.ResNet):
            return [[n.fc], [n.layer4], [n.layer3], [n.layer2], [n.conv1, n.bn1, n.layer1]]
        f = n.features  # EfficientNet : 9 étapes
        return [[n.classifier], list(f[7:]), list(f[5:7]), list(f[3:5]), list(f[:3])]

    def degeler(self, n_groupes):
        degeler_groupes(self.groupes(), n_groupes)

    def forward(self, x):

        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std  # (N, 1, H, W) [0, 1] -> ImageNet

        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self(x))
