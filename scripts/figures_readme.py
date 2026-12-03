"""Figures du README : courbes ROC des 4 méthodes sur le test (scores déjà calculés par
compare_cbis.py --split test, rien n'est ré-évalué) et un exemple de sortie de la démo.

    python scripts/figures_readme.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from mammo.utils.config import project_path  # noqa: E402

METHODES = [  # (colonne, nom, couleur, style) : couleurs en ordre fixe, style = second repère
    ("score_image", "Image entière", "#257de0", "-"),
    ("score_oracle", "Patch, emplacement réel (plafond)", "#f47230", ":"),
    ("score_pipeline", "Pipeline U-Net + patch", "#00b894", "--"),
    ("score_ensemble", "Image entière + pipeline (retenu)", "#f2a600", "-"),
]


def roc_test(scores_csv, sortie):
    df = pd.read_csv(scores_csv)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1)
    for col, nom, couleur, style in METHODES:
        d = df.dropna(subset=[col])
        fpr, tpr, _ = roc_curve(d["label"], d[col])
        ax.plot(fpr, tpr, style, color=couleur, lw=2.5 if "retenu" in nom else 2,
                label=f"{nom} : {roc_auc_score(d['label'], d[col]):.3f}")
    ax.set_xlabel("1 - spécificité (faux positifs)", color="#666666")
    ax.set_ylabel("Sensibilité (cancers détectés)", color="#666666")
    ax.set_title(f"Test CBIS-DDSM ({len(df)} mammographies), AUC par image", color="#191919", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(color="#eeeeee")
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(sortie, dpi=130)
    plt.close(fig)


def exemple_demo(sortie):
    """Sortie de la démo (demo/app.py) sur une mammographie de validation."""

    sys.path.insert(0, str(project_path("demo")))
    import app
    from PIL import Image

    boites = pd.read_csv(project_path("data/processed/cbis-ddsm-patches/boites.csv")).set_index("nom")
    scores = pd.read_csv(project_path("results/comparaison_cbis_unet_val/val/scores_par_image.csv"))
    nom = scores.loc[scores["label"] == 1, "nom"].iloc[0]
    image, galerie, _ = app.analyser(np.array(Image.open(boites.loc[nom, "source"]).convert("L")))
    patch = galerie[0][0].resize((256, 256))
    out = Image.new("RGB", (512 + 256, 512), "white")
    out.paste(image, (0, 0))
    out.paste(patch.convert("RGB"), (512, 128))
    out.save(sortie)


if __name__ == "__main__":
    dossier = project_path("results/figures")
    dossier.mkdir(parents=True, exist_ok=True)
    roc_test(project_path("results/comparaison_cbis_unet_test/test/scores_par_image.csv"), dossier / "roc_test.png")
    exemple_demo(dossier / "exemple_demo.png")
    print(f"Figures dans {dossier}")
