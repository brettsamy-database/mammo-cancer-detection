"""Chargement de labels.csv (synthétique) et de CBIS-DDSM, Dataset PyTorch."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from mammo.utils.paths import SYNTHETIC_DIR, resolve_data_path


def load_labels(csv_path=SYNTHETIC_DIR / "labels.csv"):
    """Lit labels.csv et remplace les chemins par des chemins absolus valides."""

    csv_path = Path(csv_path)
    base_dir = csv_path.parent

    df = pd.read_csv(csv_path)
    df["image_path"] = [resolve_data_path(p, base_dir) for p in df["image_path"]]
    df["mask_path"] = [resolve_data_path(p, base_dir) for p in df["mask_path"]]

    return df


def load_images(csv_path=SYNTHETIC_DIR / "labels.csv", with_masks=False):
    """Renvoie X_images (N, H, W) uint8, y_labels (N,) et éventuellement masks (N, H, W)."""

    df = load_labels(csv_path)

    X_images = np.array([np.array(Image.open(p).convert("L")) for p in df["image_path"]])
    y_labels = df["label"].to_numpy()

    if with_masks:
        masks = np.array([np.array(Image.open(p).convert("L")) for p in df["mask_path"]])
        return X_images, y_labels, masks

    return X_images, y_labels


def split(*arrays, y, test_size=0.2, random_state=42):
    """Train/test split stratifié, le même pour tous les modèles."""
    return train_test_split(*arrays, test_size=test_size, random_state=random_state, stratify=y)


class MammoDataset(Dataset):
    """Dataset PyTorch : renvoie (image (1, H, W) float [0,1], label float) ou
    (image, masque (1, H, W) float {0,1}) si target="mask"."""

    def __init__(self, images, labels=None, masks=None, target="label", transform=None):
        self.images = images
        self.labels = labels
        self.masks = masks
        self.target = target
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0) / 255.0

        mask = None
        if self.masks is not None:
            mask = (torch.tensor(self.masks[idx]) > 0).float().unsqueeze(0)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        if self.target == "mask":
            return image, mask

        return image, torch.tensor(self.labels[idx], dtype=torch.float32)


def load_cbis_ddsm(root):
    """Chargement de CBIS-DDSM : à écrire une fois les données téléchargées.

    Voir data/README.md. Le plus simple : convertir les DICOM en PNG dans
    data/processed/cbis-ddsm/ et produire un labels.csv au même format que
    le synthétique (image_path, mask_path, label) -> load_images() fonctionnera
    alors tel quel.
    """
    raise NotImplementedError(
        "Chargement CBIS-DDSM pas encore implémenté : voir data/README.md "
        "et notebooks/05_cbis_ddsm_exploration.ipynb"
    )
