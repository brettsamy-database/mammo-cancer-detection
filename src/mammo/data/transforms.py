"""Normalisation, redimensionnement, mise en forme et augmentation."""

import numpy as np
import torch
from PIL import Image


def normaliser(X):
    """uint8 [0, 255] -> float32 [0, 1]."""
    return X.astype(np.float32) / 255.0


def resize(img, size):
    """Redimensionne une image PIL ou un tableau numpy en (size, size)."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    return img.resize((size, size), resample=Image.BILINEAR)


def aplatir(X_images):
    """(N, H, W) -> (N, H*W) normalisé, format attendu par sklearn."""
    return normaliser(X_images.reshape(X_images.shape[0], -1))


def format_mlp(X_flat, y):
    """Format du réseau from scratch : X (features, N) et y (1, N)."""
    return X_flat.T, np.asarray(y).reshape(1, -1)


def format_cnn(X_images):
    """(N, H, W) -> (N, 1, H, W) normalisé, format attendu par le CNN."""
    return normaliser(X_images)[:, np.newaxis, :, :]


class RandomFlip:
    """Flip horizontal / vertical aléatoire, appliqué à l'image ET au masque."""

    def __init__(self, p_horizontal=0.5, p_vertical=0.0):
        self.p_horizontal = p_horizontal
        self.p_vertical = p_vertical

    def __call__(self, image, mask=None):
        if torch.rand(1).item() < self.p_horizontal:
            image = torch.flip(image, dims=[-1])
            mask = torch.flip(mask, dims=[-1]) if mask is not None else None
        if torch.rand(1).item() < self.p_vertical:
            image = torch.flip(image, dims=[-2])
            mask = torch.flip(mask, dims=[-2]) if mask is not None else None
        return image, mask


class RandomAugment:
    """Augmentation plus forte contre le sur-apprentissage (CBIS-DDSM : ~1900 images).

    Géométrie, appliquée à l'image ET au masque : flip horizontal, petite rotation, zoom,
    décalage. Intensité, image seule : contraste, luminosité, gamma (différences entre
    scanners / films). Amplitudes faibles : une mammographie reste une mammographie.
    """

    def __init__(self, p_horizontal=0.5, rotation=10.0, zoom=(0.9, 1.1), decalage=0.05,
                 contraste=0.15, luminosite=0.1, gamma=(0.8, 1.25)):
        self.flip = RandomFlip(p_horizontal=p_horizontal)
        self.rotation, self.zoom, self.decalage = rotation, zoom, decalage
        self.contraste, self.luminosite, self.gamma = contraste, luminosite, gamma

    @staticmethod
    def _u(a, b):
        return a + (b - a) * torch.rand(1).item()

    def __call__(self, image, mask=None):
        from torchvision.transforms.v2 import InterpolationMode
        from torchvision.transforms.v2 import functional as F

        image, mask = self.flip(image, mask)

        h, w = image.shape[-2:]
        angle = self._u(-self.rotation, self.rotation)
        echelle = self._u(*self.zoom)
        dx = int(self._u(-self.decalage, self.decalage) * w)
        dy = int(self._u(-self.decalage, self.decalage) * h)
        image = F.affine(image, angle=angle, translate=[dx, dy], scale=echelle, shear=[0.0],
                         interpolation=InterpolationMode.BILINEAR)
        if mask is not None:
            mask = F.affine(mask, angle=angle, translate=[dx, dy], scale=echelle, shear=[0.0],
                            interpolation=InterpolationMode.NEAREST)

        fond = image <= 0  # le fond noir reste noir
        image = image.clamp(0, 1) ** self._u(*self.gamma)
        image = (image - 0.5) * self._u(1 - self.contraste, 1 + self.contraste) + 0.5
        image = (image + self._u(-self.luminosite, self.luminosite)).clamp(0, 1)
        image[fond] = 0.0

        return image, mask
