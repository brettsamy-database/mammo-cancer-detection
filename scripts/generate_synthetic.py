"""Génère le dataset synthétique.

    python scripts/generate_synthetic.py --config configs/generation.yaml
"""

import argparse

from mammo.data.synthetic import generate_dataset
from mammo.utils.config import load_config, project_path
from mammo.utils.seed import set_seed


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="generation.yaml")
    parser.add_argument("--n", type=int, help="remplace n du YAML (utile pour tester)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    out_dir = project_path(cfg["out_dir"])

    df = generate_dataset(
        n=args.n or cfg["n"],
        out_dir=out_dir,
        img_size=cfg["img_size"],
        p_lesion=cfg["p_lesion"],
        p_hard_negative=cfg["p_hard_negative"],
        p_calcif_benignes=cfg["p_calcif_benignes"],
        lesion_types=tuple(cfg["lesion_types"]),
    )

    print(f"{len(df)} images écrites dans {out_dir} ({df['label'].mean():.0%} avec lésion)")


if __name__ == "__main__":
    main()
