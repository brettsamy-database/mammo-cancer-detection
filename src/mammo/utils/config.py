from pathlib import Path

import yaml

from mammo.utils.paths import CONFIGS_DIR, PROJECT_ROOT


def load_config(path):
    """Charge un YAML de configs/ (nom seul ou chemin)."""

    path = Path(path)
    if not path.exists():
        path = CONFIGS_DIR / path

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(p):
    """Chemin d'un YAML (relatif à la racine du projet) -> chemin absolu."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
