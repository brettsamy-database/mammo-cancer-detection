"""Évalue un modèle entraîné avec la config et le seuil enregistrés dans son checkpoint.

Par défaut sur la validation. Le jeu de test figé (--split test) ne sert qu'une fois, à la fin :
un modèle qu'on retouche après avoir vu le test n'a plus d'estimation honnête de ses performances.

    python scripts/evaluate.py --config configs/cnn_classif.yaml
    python scripts/evaluate.py --config configs/cnn_classif.yaml --split test
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont enregistrées dans results/

import torch  # noqa: E402

from mammo.data.datasets import check_same_generator, images_from_df, load_split  # noqa: E402
from mammo.evaluation.error_analysis import erreurs_par_groupe  # noqa: E402
from mammo.evaluation.metrics import afficher_rapport, rapport_classification  # noqa: E402
from mammo.evaluation.visualization import grille_erreurs, plot_roc_pr  # noqa: E402
from mammo.training.loop import get_device  # noqa: E402
from mammo.training.train_classifier import make_loader, predict_proba  # noqa: E402
from mammo.training.train_segmentation import evaluate_unet, make_seg_loader  # noqa: E402
from mammo.utils.config import load_config, project_path  # noqa: E402
from train import build_model  # noqa: E402  (scripts/train.py, même dossier)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML de l'entraînement (sert à trouver le checkpoint)")
    parser.add_argument("--checkpoint", help="remplace checkpoint du YAML")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    chemin = project_path(args.checkpoint or load_config(args.config)["checkpoint"])
    ckpt = torch.load(chemin, map_location=get_device())
    cfg = ckpt["config"]  # config de l'entraînement : le YAML a pu changer depuis
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])

    if args.split == "test":
        csv = project_path(cfg["test_csv"])
        check_same_generator(project_path(cfg["data_csv"]), csv)
        print("Évaluation sur le jeu de test figé : ne plus modifier le modèle après avoir vu ces chiffres.\n")
    else:
        csv = project_path(cfg["data_csv"])

    df = load_split(csv, args.split)
    X, y, masks = images_from_df(df, with_masks=True)

    out = project_path(cfg["results_dir"]) / args.split
    out.mkdir(parents=True, exist_ok=True)

    if cfg["task"] == "classification":
        y_true, probas = predict_proba(model, make_loader(X, y, cfg["batch_size"]))
        seuil = ckpt["threshold"]

        resultats = rapport_classification(y_true, probas, seuil)
        afficher_rapport(resultats)

        y_pred = (probas >= seuil).astype(int)
        erreurs = erreurs_par_groupe(df, y_true, y_pred)
        print("\nAnalyse d'erreurs\n" + erreurs.to_string(index=False))
        erreurs.to_csv(out / "erreurs_par_groupe.csv", index=False)

        noms = [Path(p).stem for p in df["image_path"]]
        plot_roc_pr(y_true, probas, seuil, save_path=out / "roc_pr.png", show=False)
        grille_erreurs(X, masks, y_true, y_pred, probas, kind="FN", noms=noms,
                       save_path=out / "faux_negatifs.png", show=False)
        grille_erreurs(X, masks, y_true, y_pred, probas, kind="FP", noms=noms,
                       save_path=out / "faux_positifs.png", show=False)
    else:
        resultats = evaluate_unet(model, make_seg_loader(X, masks, cfg["batch_size"]),
                                  threshold=ckpt["threshold"])
        print(resultats)

    (out / "metrics.json").write_text(json.dumps(resultats, indent=2))
    print(f"\nRésultats dans {out}")


if __name__ == "__main__":
    main()
