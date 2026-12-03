"""Patchs "façon U-Net" : le U-Net propose des zones sur les images train / val, on les découpe
comme le fera le pipeline et on les étiquette (1 = la zone touche une lésion maligne). Le
classifieur entraîné dessus voit les mêmes patchs qu'en utilisation, décentrés, mal cadrés et
fausses zones compris. À lancer après prepare_patches.py et l'entraînement du U-Net. Ensuite :

    python scripts/train.py --config configs/patch_cbis_resnet18_unet.yaml
    python scripts/compare_cbis.py --patch-config configs/patch_cbis_resnet18_unet.yaml

En train, on ajoute aussi les vrais patchs (lésions bien centrées) ; en val, seulement les
patchs du U-Net, pour que le choix de la meilleure epoch reflète l'usage réel. Pas de test :
le pipeline découpe les zones du test à la volée (compare_cbis.py --split test).
"""

import argparse
import json
from datetime import datetime

import pandas as pd
import torch

from mammo.data.datasets import load_split
from mammo.evaluation.pipeline import preparer_patchs_unet
from mammo.training.loop import get_device
from mammo.utils.config import load_config, project_path
from train import build_model  # scripts/train.py, même dossier


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/processed/cbis-ddsm/labels.csv")
    parser.add_argument("--patchs", default="data/processed/cbis-ddsm-patches", help="vrais patchs (+ boites.csv)")
    parser.add_argument("--unet-checkpoint", default="checkpoints/unet_cbis_resnet34_minloss.pt")
    parser.add_argument("--out", default="data/processed/cbis-ddsm-patches-unet")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--decales", type=int, default=2, help="copies décalées par zone (train)")
    args = parser.parse_args()

    device = get_device()
    ckpt = torch.load(project_path(args.unet_checkpoint), map_location=device, weights_only=False)
    unet = build_model(ckpt["config"], pretrained=False)
    unet.load_state_dict(ckpt["state_dict"])
    unet.to(device).eval()

    patchs_dir, out = project_path(args.patchs), project_path(args.out)
    vrais = pd.read_csv(patchs_dir / "labels.csv")
    boites = pd.read_csv(patchs_dir / "boites.csv").set_index("nom")
    images = pd.concat([load_split(project_path(args.images), s) for s in ("train", "val")], ignore_index=True)

    df = preparer_patchs_unet(images, vrais, boites, unet, device, out, seuil=ckpt["threshold"],
                              top_k=args.top_k, n_decales=args.decales)

    # + vrais patchs du train (chemins relatifs au nouveau dossier)
    rel = "../" + patchs_dir.name + "/"
    v = vrais[vrais["split"] == "train"].copy()
    v["image_path"], v["mask_path"] = rel + v["image_path"], rel + v["mask_path"]
    v["origine"], v["zone_touche_lesion"], v["decale"] = "vrai", True, False
    df = pd.concat([df, v[[c for c in df.columns if c in v.columns]]], ignore_index=True)
    df.to_csv(out / "labels.csv", index=False)

    meta = {"source": "zones du U-Net sur CBIS-DDSM + vrais patchs (train)", "unet": args.unet_checkpoint,
            "top_k": args.top_k, "decales": args.decales, "seuil": ckpt["threshold"],
            "generator_version": f"cbis-ddsm-patchs-unet-{args.top_k}-{args.decales}",
            "n_patchs": int(len(df)), "created": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"{len(df)} patchs dans {out}")
    print(df.groupby(["split", "origine", "label"]).size().unstack(fill_value=0).rename(columns={0: "non maligne", 1: "maligne"}))
    u = df[(df["origine"] == "unet") & ~df["decale"]]
    print(f"\nZones du U-Net : {len(u)}, dont {u['zone_touche_lesion'].mean():.0%} touchent une lésion")


if __name__ == "__main__":
    main()
