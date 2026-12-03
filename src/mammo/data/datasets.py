"""Chargement de labels.csv (synthétique) et de CBIS-DDSM, Dataset PyTorch."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from mammo.data.synthetic import assigner_split
from mammo.utils.paths import SYNTHETIC_DIR, resolve_data_path


def load_labels(csv_path=SYNTHETIC_DIR / "labels.csv"):
    """Lit labels.csv et remplace les chemins par des chemins absolus valides."""

    csv_path = Path(csv_path)
    base_dir = csv_path.parent

    df = pd.read_csv(csv_path)
    df["image_path"] = [resolve_data_path(p, base_dir) for p in df["image_path"]]
    df["mask_path"] = [resolve_data_path(p, base_dir) for p in df["mask_path"]]

    return df


def load_split(csv_path, split):
    """Lignes de labels.csv d'une partie du dataset : "train", "val" ou "test".

    Le split est lu dans la colonne split (tirée une fois à la génération), jamais
    recalculé : tous les scripts et notebooks utilisent exactement les mêmes images.
    """

    df = load_labels(csv_path)

    if "split" not in df.columns:
        print(f"{csv_path} n'a pas de colonne split (ancien format) : train/val tirés avec la graine 0")
        df["split"] = assigner_split(df)

    partie = df[df["split"] == split].reset_index(drop=True)

    if partie.empty:
        raise ValueError(f"Aucune image '{split}' dans {csv_path}")

    return partie


def images_from_df(df, with_masks=False):
    """X_images (N, H, W) uint8, y_labels (N,) et éventuellement masks (N, H, W),
    dans l'ordre des lignes de df."""

    X_images = np.array([np.array(Image.open(p).convert("L")) for p in df["image_path"]])
    y_labels = df["label"].to_numpy()

    if with_masks:
        masks = np.array([np.array(Image.open(p).convert("L")) for p in df["mask_path"]])
        return X_images, y_labels, masks

    return X_images, y_labels


def load_images(csv_path=SYNTHETIC_DIR / "labels.csv", with_masks=False, split=None):
    """Images et labels de tout le CSV, ou seulement d'une partie (split="train", "val", "test")."""

    df = load_labels(csv_path) if split is None else load_split(csv_path, split)

    return images_from_df(df, with_masks)


def read_meta(csv_path):
    """Contenu du meta.json écrit à côté du CSV par generate_dataset ({} s'il n'existe pas)."""

    meta = Path(csv_path).parent / "meta.json"

    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


def check_same_generator(csv_a, csv_b):
    """Prévient si deux datasets synthétiques ne viennent pas du même générateur
    (typiquement : jeu de test figé généré avant une modification de synthetic.py)."""

    a, b = read_meta(csv_a), read_meta(csv_b)

    for cle in ("generator_version", "img_size"):
        if a.get(cle) != b.get(cle):
            print(f"Attention : {cle} diffère entre {csv_a} ({a.get(cle)}) et {csv_b} ({b.get(cle)}).\n"
                  "Les deux datasets ne viennent pas du même générateur : les résultats sur le test "
                  "ne sont pas comparables. Si c'est voulu : generate_synthetic.py --regenerate-test")
            return False

    return True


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


def load_cbis_ddsm(split, with_masks=False, csv_path=None):
    """Images CBIS-DDSM préparées par scripts/prepare_cbis_ddsm.py (split "train", "val", "test")."""

    from mammo.utils.paths import PROCESSED_DIR

    csv_path = Path(csv_path or PROCESSED_DIR / "cbis-ddsm" / "labels.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} n'existe pas : lancer d'abord "
                                "python scripts/prepare_cbis_ddsm.py (voir data/README.md)")

    return load_images(csv_path, with_masks=with_masks, split=split)
