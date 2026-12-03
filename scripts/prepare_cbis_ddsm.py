"""Convertit CBIS-DDSM (JPEG Kaggle, dans data/raw/cbis-ddsm/) en PNG + labels.csv dans
data/processed/cbis-ddsm/, au même format que le synthétique. Ensuite :

    python scripts/train.py --config configs/cnn_cbis.yaml
    python scripts/evaluate.py --config configs/cnn_cbis.yaml

    python scripts/prepare_cbis_ddsm.py                       # 512 x 512, tout le dataset
    python scripts/prepare_cbis_ddsm.py --limit 20            # essai rapide (20 images par split)
    python scripts/prepare_cbis_ddsm.py --size 256 --out data/processed/cbis-ddsm-256
"""

import argparse
import os

from mammo.data.cbis import preparer_cbis
from mammo.utils.config import project_path


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/cbis-ddsm")
    parser.add_argument("--out", default="data/processed/cbis-ddsm")
    parser.add_argument("--size", type=int, default=512, help="côté des PNG (multiple de 16 pour le U-Net)")
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="nombre d'images par split (essai)")
    args = parser.parse_args()

    df = preparer_cbis(project_path(args.raw), project_path(args.out), taille=args.size,
                       val_size=args.val_size, seed=args.seed, workers=args.workers, limite=args.limit)

    print(f"\n{len(df)} images dans {project_path(args.out)}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "bénin", 1: "malin"}))
    print("\nPar type de lésion :")
    print(df.groupby(["split", "lesion_type"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
