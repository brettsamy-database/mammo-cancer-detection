"""U-Net léger pour la tâche 2 : localiser la lésion (prédire le masque)."""

import torch
import torch.nn as nn


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Entrée (B, 1, H, W), sortie (B, 1, H, W) en logits. H et W multiples de 2**depth."""

    def __init__(self, in_channels=1, out_channels=1, base=16, depth=3):

        super().__init__()

        chans = [base * 2 ** i for i in range(depth + 1)]

        self.downs = nn.ModuleList()
        prev = in_channels
        for ch in chans[:-1]:
            self.downs.append(double_conv(prev, ch))
            prev = ch

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(chans[-2], chans[-1])

        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for ch in reversed(chans[:-1]):
            self.ups.append(nn.ConvTranspose2d(ch * 2, ch, 2, stride=2))
            self.up_convs.append(double_conv(ch * 2, ch))

        self.head = nn.Conv2d(chans[0], out_channels, 1)

    def forward(self, x):

        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            x = conv(torch.cat([skip, x], dim=1))

        return self.head(x)


class PretrainedUNet(nn.Module):
    """U-Net dont l'encodeur est un ResNet pré-entraîné sur ImageNet (même idée que le
    classifieur : les filtres de bords / textures existent déjà, seul le décodeur est neuf).

    Encodeur : sorties du ResNet à 1/2, 1/4, 1/8, 1/16, 1/32 de la résolution ; décodeur : on
    ré-agrandit par 2 en concaténant la sortie de l'encodeur de même taille (connexions du
    U-Net), puis une dernière montée jusqu'à la taille d'entrée. Entrée (B, 1, H, W) en
    niveaux de gris [0, 1], H et W multiples de 32 ; sortie en logits, comme UNet.
    """

    def __init__(self, backbone="resnet34", pretrained=True):

        super().__init__()
        from torchvision import models

        constructeurs = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
        }
        if backbone not in constructeurs:
            raise ValueError(f"encodeur inconnu : {backbone} (choix : {', '.join(constructeurs)})")
        constructeur, poids = constructeurs[backbone]
        r = constructeur(weights=poids if pretrained else None)

        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # 1/2,  64 canaux
        self.layer1 = nn.Sequential(r.maxpool, r.layer1)            # 1/4,  64
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4  # 1/8, 1/16, 1/32

        self.dec4 = double_conv(512 + 256, 256)
        self.dec3 = double_conv(256 + 128, 128)
        self.dec2 = double_conv(128 + 64, 64)
        self.dec1 = double_conv(64 + 64, 32)
        self.dec0 = double_conv(32, 16)
        self.head = nn.Conv2d(16, 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def groupes(self):
        """Pour le dégel progressif : décodeur (neuf) d'abord, premières couches en dernier."""
        decodeur = [self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.head]
        return [decodeur, [self.layer4], [self.layer3], [self.layer2], [self.stem, self.layer1]]

    def degeler(self, n_groupes):
        from mammo.models.pretrained import degeler_groupes
        degeler_groupes(self.groupes(), n_groupes)

    def forward(self, x):

        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        s1 = self.stem(x)
        s2 = self.layer1(s1)
        s3 = self.layer2(s2)
        s4 = self.layer3(s3)
        x = self.layer4(s4)

        x = self.dec4(torch.cat([self.up(x), s4], dim=1))
        x = self.dec3(torch.cat([self.up(x), s3], dim=1))
        x = self.dec2(torch.cat([self.up(x), s2], dim=1))
        x = self.dec1(torch.cat([self.up(x), s1], dim=1))

        return self.head(self.dec0(self.up(x)))
