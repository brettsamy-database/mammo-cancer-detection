"""Compare, sur les MÊMES mammographies et avec un score PAR IMAGE :

1. image entière     : classifieur sur la mammographie 512 (cnn_cbis_resnet18_v2) ;
2. patch, oracle     : classifieur de patch sur les vraies lésions (emplacement donné par le
                       radiologue), score de l'image = sa lésion la plus suspecte. Plafond :
                       "si la localisation était parfaite" ;
3. pipeline          : le U-Net propose les zones, le classifieur de patch les juge ;
4. image + pipeline  : moyenne des scores 1 et 3.

L'écart entre 2 et 3 = ce que coûte la localisation par le U-Net.

    python scripts/compare_cbis.py                 # validation
    python scripts/compare_cbis.py --split test    # une seule fois, modèles choisis
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mammo.data.datasets import images_from_df, load_split
from mammo.evaluation.pipeline import pipeline_images, probas_patchs, tableau_comparaison
from mammo.training.loop import get_device
from mammo.training.train_classifier import make_loader, predict_proba
from mammo.utils.config import load_config, project_path
from train import build_model  # scripts/train.py, même dossier


def charger(config, device, checkpoint=None):
    """Modèle + config d'entraînement depuis le checkpoint désigné par le YAML (ou donné)."""

    chemin = checkpoint or load_config(config)["checkpoint"]
    ckpt = torch.load(project_path(chemin), map_location=device, weights_only=False)
    model = build_model(ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--image-config", default="configs/cnn_cbis_resnet18_v2.yaml")
    parser.add_argument("--patch-config", default="configs/patch_cbis_resnet18.yaml")
    parser.add_argument("--unet-config", default="configs/unet_cbis_resnet34.yaml")
    parser.add_argument("--unet-checkpoint", default="checkpoints/unet_cbis_resnet34_minloss.pt",
                        help="U-Net retenu (choisi AVANT de voir le pipeline : plus petite loss de validation)")
    parser.add_argument("--vrais-patchs", default="data/processed/cbis-ddsm-patches/labels.csv",
                        help="vrais patchs (ligne oracle) et boites.csv")
    parser.add_argument("--top-k", type=int, default=3, help="zones candidates gardées par image")
    parser.add_argument("--seuil", type=float, help="seuil de la carte U-Net (défaut : celui du checkpoint)")
    parser.add_argument("--image-checkpoint", help="remplace le checkpoint du YAML image (ex. une autre graine)")
    parser.add_argument("--patch-checkpoint", help="remplace le checkpoint du YAML patch (ex. une autre graine)")
    parser.add_argument("--out", default="results/comparaison_cbis")
    args = parser.parse_args()

    device = get_device()
    classif_image, ck_image = charger(args.image_config, device, args.image_checkpoint)
    classif_patch, ck_patch = charger(args.patch_config, device, args.patch_checkpoint)
    unet, ck_unet = charger(args.unet_config, device, args.unet_checkpoint)
    seuil = args.seuil if args.seuil is not None else ck_unet["threshold"]

    csv_images = project_path(ck_image["config"]["data_csv"])
    csv_patchs = project_path(args.vrais_patchs)
    images = load_split(csv_images, args.split)
    images["nom"] = images["image_path"].map(lambda p: Path(p).stem)
    if args.split == "test":
        print("Jeu de test : ne plus rien régler après avoir vu ces chiffres.\n")

    # 1. image entière
    X, y = images_from_df(images)
    _, images["score_image"] = predict_proba(classif_image, make_loader(X, y, 16))

    # 2. patch oracle : vraies lésions, maximum par image
    patchs = load_split(csv_patchs, args.split)
    Xp, _ = images_from_df(patchs)
    patchs["p"] = probas_patchs(classif_patch, Xp, device)
    images["score_oracle"] = images["nom"].map(patchs.groupby("image_source")["p"].max())

    # 3. pipeline U-Net + patch
    boites = pd.read_csv(csv_patchs.parent / "boites.csv").set_index("nom")
    res = pipeline_images(images, boites, unet, classif_patch, device, seuil=seuil, top_k=args.top_k,
                          taille_patch=ck_patch["config"]["img_size"])
    images = images.merge(res, on="nom")
    images["score_ensemble"] = (images["score_image"] + images["score_pipeline"]) / 2

    manque = images["score_oracle"].isna().sum()
    if manque:
        print(f"{manque} images sans patch (oracle) : exclues de la ligne oracle")

    t = tableau_comparaison(images, {"1. image entière": "score_image",
                                     "2. patch, emplacement réel (plafond)": "score_oracle",
                                     "3. pipeline U-Net + patch": "score_pipeline",
                                     "4. image entière + pipeline": "score_ensemble"})
    pd.set_option("display.width", 140)
    print(f"Comparaison sur {len(images)} mammographies ({args.split}) :\n")
    print(t.round(3).to_string(index=False))

    n, touchees = images["n_lesions"].sum(), images["n_lesions_touchees"].sum()
    print(f"\nU-Net (seuil {seuil}, top {args.top_k} zones) : {touchees}/{n} lésions touchées "
          f"({touchees / max(n, 1):.0%}), {images['n_zones'].mean():.1f} zones par image en moyenne, "
          f"{(images['n_lesions_touchees'] > 0).mean():.0%} des images avec au moins une lésion touchée")
    for lt in ("calcifications", "mass"):
        g = images[images["lesion_type"] == lt]
        print(f"  {lt} : {g['n_lesions_touchees'].sum()}/{g['n_lesions'].sum()} lésions touchées")

    out = project_path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "tableau.csv", index=False)
    images.drop(columns=["image_path", "mask_path"]).to_csv(out / "scores_par_image.csv", index=False)
    print(f"\nRésultats dans {out}")


if __name__ == "__main__":
    main()
