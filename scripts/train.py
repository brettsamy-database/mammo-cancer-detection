"""Entraîne un modèle à partir d'un YAML de configs/ : apprentissage sur train, early stopping
sur la validation, puis sauvegarde du meilleur modèle avec sa config et son seuil de décision.

    python scripts/train.py --config configs/cnn_classif.yaml
    python scripts/train.py --config configs/unet_segmentation.yaml
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont enregistrées dans results/

import torch  # noqa: E402

from mammo.data.datasets import images_from_df, load_split  # noqa: E402
from mammo.data.transforms import RandomAugment, RandomFlip  # noqa: E402
from mammo.evaluation.metrics import auc_scores, scores_au_seuil, seuil_pour_recall  # noqa: E402
from mammo.evaluation.visualization import plot_learning_curves  # noqa: E402
from mammo.models.cnn import CancerCNN  # noqa: E402
from mammo.models.pretrained import PretrainedClassifier  # noqa: E402
from mammo.models.segmentation import PretrainedUNet, UNet  # noqa: E402
from mammo.training.train_classifier import make_loader, predict_proba, train_cnn  # noqa: E402
from mammo.training.train_segmentation import evaluate_unet, make_seg_loader, train_unet  # noqa: E402
from mammo.utils.config import load_config, project_path  # noqa: E402
from mammo.utils.seed import set_seed  # noqa: E402


def build_model(cfg, pretrained=True):
    """pretrained=False quand les poids viennent ensuite d'un checkpoint (evaluate.py)."""
    if cfg["task"] == "classification" and cfg.get("model", "cancer_cnn") != "cancer_cnn":
        return PretrainedClassifier(backbone=cfg["model"], pretrained=pretrained, dropout=cfg["dropout"])
    if cfg["task"] == "classification":
        channels = tuple(cfg.get("channels", (32, 64, 128, 256)))
        return CancerCNN(img_size=cfg["img_size"], dropout=cfg["dropout"], channels=channels)
    if cfg.get("model", "unet") != "unet":
        return PretrainedUNet(backbone=cfg["model"], pretrained=pretrained)
    return UNet(base=cfg["base_channels"], depth=cfg["depth"])


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, help="remplace epochs du YAML")
    parser.add_argument("--seed", type=int, help="remplace seed du YAML ; checkpoint et résultats "
                        "suffixés _seed<N> (variance d'une même recette, scripts/graines_cbis.py)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
        ckpt = Path(cfg["checkpoint"])
        cfg["checkpoint"] = str(ckpt.with_name(f"{ckpt.stem}_seed{args.seed}{ckpt.suffix}"))
        cfg["results_dir"] = f"{cfg['results_dir']}_seed{args.seed}"
    set_seed(cfg["seed"])

    csv = project_path(cfg["data_csv"])
    df_train, df_val = load_split(csv, "train"), load_split(csv, "val")
    # augmentation: true -> flip horizontal ; "forte" -> RandomAugment (rotation, zoom, contraste...)
    aug = cfg.get("augmentation")
    transform = RandomAugment() if aug == "forte" else RandomFlip() if aug else None
    model = build_model(cfg)
    reglages = {"epochs": cfg["epochs"], "lr": cfg["lr"], "patience": cfg["patience"],
                "weight_decay": cfg.get("weight_decay", 0.0), "lr_patience": cfg.get("lr_patience"),
                # "auc" / "dice" -> métrique de validation (à maximiser), sinon la loss
                "monitor": "loss" if cfg.get("monitor", "loss") == "loss" else "metric",
                "amp": cfg.get("amp", False), "min_delta": cfg.get("min_delta", 0.0)}
    if cfg.get("unfreeze_on_plateau"):
        # dégel sur plateau : un groupe de couches de plus quand l'AUC progresse trop peu
        n_groupes = len(model.groupes())

        def etape(model, k):
            model.degeler(k)

        reglages.update(etape=etape, n_etapes=n_groupes, plateau_etape=cfg["unfreeze_on_plateau"],
                        gain_min_etape=cfg.get("unfreeze_min_gain", 0.0))

    if cfg["task"] == "classification":
        X_train, y_train = images_from_df(df_train)
        X_val, y_val = images_from_df(df_val)
        train_loader = make_loader(X_train, y_train, cfg["batch_size"], shuffle=True, transform=transform)
        val_loader = make_loader(X_val, y_val, cfg["batch_size"])

        history = train_cnn(model, train_loader, val_loader, **reglages)

        # Seuil choisi sur la validation pour atteindre le rappel visé, puis figé pour le test
        y_true, probas = predict_proba(model, val_loader)
        seuil = seuil_pour_recall(y_true, probas, cfg["target_recall"])
        val_metrics = {**auc_scores(y_true, probas), **scores_au_seuil(y_true, probas, seuil)}
        nom_metrique = "AUC validation"
    else:
        X_train, _, m_train = images_from_df(df_train, with_masks=True)
        X_val, _, m_val = images_from_df(df_val, with_masks=True)
        train_loader = make_seg_loader(X_train, m_train, cfg["batch_size"], shuffle=True, transform=transform)
        val_loader = make_seg_loader(X_val, m_val, cfg["batch_size"])

        metrique = "Detection" if cfg.get("monitor") == "detection" else "Dice"
        top_k = cfg.get("top_k", 3)
        history = train_unet(model, train_loader, val_loader, threshold=cfg["threshold"], metrique=metrique,
                             top_k=top_k, **reglages)

        seuil = cfg["threshold"]
        val_metrics = evaluate_unet(model, val_loader, threshold=seuil, top_k=top_k)
        nom_metrique = f"{metrique} validation"

    checkpoint = project_path(cfg["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": cfg,  # evaluate.py reconstruit le modèle avec cette config, pas avec le YAML actuel
        "threshold": seuil,
        "best_epoch": history["best_epoch"],
        "val_metrics": val_metrics,
    }, checkpoint)

    if "poids_min_loss" in history:
        # second candidat : plus petite loss de validation (voir fit)
        autre = checkpoint.with_name(checkpoint.stem + "_minloss.pt")
        torch.save({"state_dict": history.pop("poids_min_loss"), "config": {**cfg, "checkpoint": str(autre)},
                    "threshold": seuil, "best_epoch": history["epoch_min_loss"]}, autre)
        print(f"Second candidat (plus petite loss de validation, epoch {history['epoch_min_loss']}) : {autre}")

    results_dir = project_path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_learning_curves(history, nom_metrique, save_path=results_dir / "learning_curves.png", show=False)

    print(f"\nMeilleure epoch : {history['best_epoch']} ; modèle sauvegardé dans {checkpoint}")
    print("Validation :", {k: round(v, 4) for k, v in val_metrics.items()})


if __name__ == "__main__":
    main()
