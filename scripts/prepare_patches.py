"""Patchs de lésions à pleine résolution, découpés dans les JPEG d'origine de CBIS-DDSM autour
de chaque anomalie (voir src/mammo/data/patches.py). À lancer APRÈS prepare_cbis_ddsm.py : le
split train / val / test est repris de ses labels.csv. Ensuite :

    python scripts/train.py --config configs/patch_cbis_resnet18.yaml
    python scripts/evaluate.py --config configs/patch_cbis_resnet18.yaml

    python scripts/prepare_patches.py --raw <dossier CBIS-DDSM>
    python scripts/prepare_patches.py --raw ... --limit 10        # essai rapide
"""

import argparse
import os

from mammo.data.patches import preparer_patchs
from mammo.utils.config import project_path


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/cbis-ddsm")
    parser.add_argument("--images", default="data/processed/cbis-ddsm/labels.csv",
                        help="labels.csv des images 512 (pour le split)")
    parser.add_argument("--out", default="data/processed/cbis-ddsm-patches")
    parser.add_argument("--size", type=int, default=256, help="côté des patchs PNG")
    parser.add_argument("--min-side", type=int, default=256, help="côté minimal du carré, en pixels d'origine")
    parser.add_argument("--margin", type=float, default=1.25, help="carré = marge x plus grand côté de la lésion")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="nombre d'images par split (essai)")
    args = parser.parse_args()

    df = preparer_patchs(project_path(args.raw), project_path(args.images), project_path(args.out),
                         taille=args.size, cote_min=args.min_side, marge=args.margin,
                         workers=args.workers, limite=args.limit)

    print(f"\n{len(df)} patchs dans {project_path(args.out)}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "bénin", 1: "malin"}))
    print("\nPar type de lésion :")
    print(df.groupby(["split", "lesion_type"]).size().unstack(fill_value=0))
    print("\nCôté du carré découpé (pixels d'origine) :", df["cote_origine"].describe().round(0).to_dict())


if __name__ == "__main__":
    main()
