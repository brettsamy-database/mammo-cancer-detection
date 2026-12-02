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
