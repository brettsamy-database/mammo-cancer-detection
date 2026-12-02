"""Génère le dataset synthétique : train/val dans data/synthetic/ et, s'il n'existe pas
encore, le jeu de test figé dans data/synthetic_test/.

    python scripts/generate_synthetic.py --config configs/generation.yaml
    python scripts/generate_synthetic.py --n 200            # petit essai
    python scripts/generate_synthetic.py --regenerate-test  # après une modification du générateur
"""

import argparse

from mammo.data.datasets import check_same_generator
from mammo.data.synthetic import generate_dataset, parametres_generation
from mammo.utils.config import load_config, project_path


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="generation.yaml")
    parser.add_argument("--n", type=int, help="remplace n du YAML (utile pour tester)")
    parser.add_argument("--regenerate-test", action="store_true",
                        help="refait le jeu de test figé (à faire seulement si le générateur a changé)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg["test_seed"] == cfg["seed"]:
        raise ValueError("test_seed doit être différent de seed, sinon le test contient les images du train")
    params = parametres_generation(cfg)

    out_dir = project_path(cfg["out_dir"])
    df = generate_dataset(n=args.n or cfg["n"], out_dir=out_dir, img_size=cfg["img_size"],
                          seed=cfg["seed"], val_size=cfg["val_size"], **params)

    print(f"{len(df)} images dans {out_dir} ({df['label'].mean():.0%} avec lésion)")
    print(df.groupby(["split", "lesion_type"]).size().unstack(fill_value=0))

    test_dir = project_path(cfg["test_out_dir"])
    if (test_dir / "labels.csv").exists() and not args.regenerate_test:
        print(f"\nJeu de test figé conservé tel quel : {test_dir}")
    else:
        df_test = generate_dataset(n=cfg["test_n"], out_dir=test_dir, img_size=cfg["img_size"],
                                   seed=cfg["test_seed"], split="test", **params)
        print(f"\n{len(df_test)} images de test dans {test_dir} ({df_test['label'].mean():.0%} avec lésion)")

    check_same_generator(out_dir / "labels.csv", test_dir / "labels.csv")


if __name__ == "__main__":
    main()
