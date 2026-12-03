"""Variance d'une même recette : relance compare_cbis.py pour chaque graine d'entraînement
(classifieur image entière ET classifieur de patch "façon U-Net" ré-entraînés avec la même
config, seule la graine change) et résume chaque AUC en moyenne ± écart-type.

Le U-Net reste le même pour toutes les graines (un seul entraînement, 2 h 30).
Aucun réglage n'est choisi ici : la recette est figée, on mesure seulement sa stabilité.

    python scripts/train.py --config configs/cnn_cbis_resnet18_v2.yaml --seed 1   # idem --seed 2
    python scripts/train.py --config configs/patch_cbis_resnet18_unet.yaml --seed 1
    python scripts/graines_cbis.py --split val
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from mammo.utils.config import load_config, project_path

IMAGE_CFG = "configs/cnn_cbis_resnet18_v2.yaml"
PATCH_CFG = "configs/patch_cbis_resnet18_unet.yaml"


def checkpoint_graine(config, graine, graine_yaml):
    """Graine du YAML -> checkpoint du YAML ; autre graine -> <checkpoint>_seed<N>.pt (train.py --seed)."""

    ckpt = Path(load_config(config)["checkpoint"])
    return ckpt if graine == graine_yaml else ckpt.with_name(f"{ckpt.stem}_seed{graine}{ckpt.suffix}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--graines", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--out", default="results/graines_cbis")
    args = parser.parse_args()

    graine_yaml = load_config(IMAGE_CFG)["seed"]
    script = Path(__file__).with_name("compare_cbis.py")
    tableaux = []
    for g in args.graines:
        out = Path(args.out) / f"graine{g}"
        print(f"===== graine {g} =====", flush=True)
        subprocess.run([sys.executable, str(script), "--split", args.split,
                        "--image-config", IMAGE_CFG, "--patch-config", PATCH_CFG,
                        "--image-checkpoint", str(checkpoint_graine(IMAGE_CFG, g, graine_yaml)),
                        "--patch-checkpoint", str(checkpoint_graine(PATCH_CFG, g, graine_yaml)),
                        "--out", str(out)], check=True)
        t = pd.read_csv(project_path(out) / args.split / "tableau.csv")
        tableaux.append(t.assign(graine=g))

    tous = pd.concat(tableaux, ignore_index=True)
    colonnes = [c for c in tous.columns if c.startswith("AUC")]
    resume = tous.groupby("méthode", sort=False)[colonnes].agg(["mean", "std"])
    lisible = pd.DataFrame({c: [f"{m:.3f} ± {s:.3f}" for m, s in resume[c].values] for c in colonnes},
                           index=resume.index).reset_index()

    # l'écart qui compte : combinaison - image entière, graine par graine (même entraînement image)
    piv = tous.pivot(index="graine", columns="méthode", values="AUC image")
    ecart = piv["4. image entière + pipeline"] - piv["1. image entière"]

    pd.set_option("display.width", 160)
    print(f"\n{args.split} : moyenne ± écart-type sur {len(args.graines)} graines {args.graines}\n")
    print(lisible.to_string(index=False))
    print(f"\nCombinaison - image entière (AUC image), par graine : "
          + ", ".join(f"{e:+.3f}" for e in ecart) + f"  (moyenne {ecart.mean():+.3f})")

    dossier = project_path(args.out) / args.split
    dossier.mkdir(parents=True, exist_ok=True)
    tous.to_csv(dossier / "par_graine.csv", index=False)
    lisible.to_csv(dossier / "resume.csv", index=False)
    print(f"\nRésultats dans {dossier}")


if __name__ == "__main__":
    main()
