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
