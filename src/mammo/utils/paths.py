"""Chemins centralisés du projet.

Tous les chemins partent de la racine du projet, quel que soit le dossier
depuis lequel on lance un notebook ou un script.
La variable d'environnement MAMMO_DATA_DIR permet de pointer ailleurs
(ex. Google Drive sur Colab).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = Path(os.environ.get("MAMMO_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CBIS_DDSM_DIR = RAW_DIR / "cbis-ddsm"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"

CONFIGS_DIR = PROJECT_ROOT / "configs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"


def resolve_data_path(path, base_dir):
    """Retrouve un fichier listé dans un labels.csv.

    - chemin absolu existant : renvoyé tel quel
    - chemin relatif au dossier du CSV (format actuel : "images/img_00000.png")
    - ancien format avec préfixe ("dataset2_mamo_synthetique/images/img_00000.png") :
      on garde seulement les deux derniers éléments (remplace les .replace(...)).
    """
    path = Path(path)
    base_dir = Path(base_dir)

    if path.is_absolute() and path.exists():
        return path

    candidat = base_dir / path
    if candidat.exists():
        return candidat

    return base_dir / Path(*path.parts[-2:])


def ensure_dirs():
    for d in (SYNTHETIC_DIR, PROCESSED_DIR, CBIS_DDSM_DIR, CHECKPOINTS_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
