import numpy as np
import pandas as pd

from mammo.data.datasets import load_images
from mammo.data.synthetic import generate_dataset, generate_mammography
from mammo.utils.paths import resolve_data_path
from mammo.utils.seed import set_seed


def test_image_bonne_taille():
    set_seed(0)
    im, label, mask = generate_mammography(size=128)
    assert im.size == (128, 128)
    assert mask.size == (128, 128)
    assert label in (0, 1)


def test_masque_coherent_avec_label():
    set_seed(0)
    for _ in range(30):
        _, label, mask = generate_mammography(size=128)
        if label == 1:
            assert np.array(mask).max() > 0
        else:
            assert np.array(mask).max() == 0


def test_generate_dataset_et_rechargement(tmp_path):
    set_seed(0)
    df = generate_dataset(n=6, out_dir=tmp_path, img_size=64)

    assert (tmp_path / "labels.csv").exists()
    assert df["image_path"][0] == "images/img_00000.png"

    X, y, masks = load_images(tmp_path / "labels.csv", with_masks=True)
    assert X.shape == (6, 64, 64)
    assert masks.shape == (6, 64, 64)
    assert y.shape == (6,)


def test_ancien_format_csv(tmp_path):
    """Les CSV générés avec l'ancien notebook ("dataset2_mamo_synthetique/images/...")
    doivent encore se charger."""
    set_seed(0)
    generate_dataset(n=2, out_dir=tmp_path, img_size=32)

    df = pd.read_csv(tmp_path / "labels.csv")
    df["image_path"] = "dataset2_mamo_synthetique/" + df["image_path"]
    df["mask_path"] = "dataset2_mamo_synthetique/" + df["mask_path"]
    df.to_csv(tmp_path / "labels.csv", index=False)

    p = resolve_data_path(df["image_path"][0], tmp_path)
    assert p.exists()

    X, y = load_images(tmp_path / "labels.csv")
    assert X.shape == (2, 32, 32)
