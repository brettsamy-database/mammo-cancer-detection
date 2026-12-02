"""Entraîne un modèle à partir d'un YAML de configs/.

    python scripts/train.py --config configs/cnn_classif.yaml
    python scripts/train.py --config configs/unet_segmentation.yaml
"""

import argparse
import json

import torch

from mammo.data.datasets import load_images, split
from mammo.data.transforms import RandomFlip
from mammo.models.cnn import CancerCNN
from mammo.models.segmentation import UNet
from mammo.training.train_classifier import make_loaders, train_cnn
from mammo.training.train_segmentation import make_seg_loaders, train_unet
from mammo.utils.config import load_config, project_path
from mammo.utils.seed import set_seed


def build_model(cfg):
    if cfg["task"] == "classification":
        return CancerCNN(img_size=cfg["img_size"], dropout=cfg["dropout"])
    return UNet(base=cfg["base_channels"], depth=cfg["depth"])


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, help="remplace epochs du YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    epochs = args.epochs or cfg["epochs"]

    X, y, masks = load_images(project_path(cfg["data_csv"]), with_masks=True)
    X_train, X_test, y_train, y_test, m_train, m_test = split(
        X, y, masks, y=y, test_size=cfg["test_size"], random_state=cfg["seed"])

    transform = RandomFlip() if cfg.get("augmentation") else None
    model = build_model(cfg)

    if cfg["task"] == "classification":
        train_loader, _ = make_loaders(X_train, y_train, X_test, y_test,
                                       batch_size=cfg["batch_size"], transform=transform)
        history = train_cnn(model, train_loader, epochs=epochs, lr=cfg["lr"])
    else:
        train_loader, _ = make_seg_loaders(X_train, m_train, X_test, m_test,
                                           batch_size=cfg["batch_size"], transform=transform)
        history = train_unet(model, train_loader, epochs=epochs, lr=cfg["lr"])

    checkpoint = project_path(cfg["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    results_dir = project_path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "history.json").write_text(json.dumps(history, indent=2))

    print("Poids sauvegardés dans", checkpoint)


if __name__ == "__main__":
    main()
