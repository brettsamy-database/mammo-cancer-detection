"""Évalue un modèle entraîné sur le jeu de test (même split que train.py).

    python scripts/evaluate.py --config configs/cnn_classif.yaml
"""

import argparse
import json

import torch

from mammo.data.datasets import load_images, split
from mammo.evaluation.metrics import afficher_scores
from mammo.training.train_classifier import evaluate_cnn, get_device, make_loaders
from mammo.training.train_segmentation import evaluate_unet, make_seg_loaders
from mammo.utils.config import load_config, project_path
from train import build_model  # scripts/train.py (même dossier)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="remplace checkpoint du YAML")
    args = parser.parse_args()

    cfg = load_config(args.config)

    X, y, masks = load_images(project_path(cfg["data_csv"]), with_masks=True)
    X_train, X_test, y_train, y_test, m_train, m_test = split(
        X, y, masks, y=y, test_size=cfg["test_size"], random_state=cfg["seed"])

    model = build_model(cfg)
    checkpoint = project_path(args.checkpoint or cfg["checkpoint"])
    model.load_state_dict(torch.load(checkpoint, map_location=get_device()))

    if cfg["task"] == "classification":
        _, test_loader = make_loaders(X_train, y_train, X_test, y_test, batch_size=cfg["batch_size"])
        truths, predictions, _ = evaluate_cnn(model, test_loader, threshold=cfg["threshold"])
        resultats = afficher_scores(truths, predictions)
    else:
        _, test_loader = make_seg_loaders(X_train, m_train, X_test, m_test, batch_size=cfg["batch_size"])
        resultats = evaluate_unet(model, test_loader, threshold=cfg["threshold"])
        print(resultats)

    results_dir = project_path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(
        json.dumps({k: float(v) for k, v in resultats.items()}, indent=2))


if __name__ == "__main__":
    main()
