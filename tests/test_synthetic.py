import json

import numpy as np
import pandas as pd
from PIL import Image

from mammo.data.datasets import check_same_generator, load_images, load_split
from mammo.data.synthetic import generate_dataset, generate_mammography, mesurer_lesion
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


def test_infos_coherentes_avec_label():
    set_seed(0)
    for _ in range(30):
        infos = {}
        _, label, _ = generate_mammography(size=64, infos=infos)
        assert (infos["lesion_type"] != "none") == (label == 1)
        if label == 1:
            assert not infos["hard_negative"] and not infos["benign_calcifications"]


def test_generate_dataset_et_rechargement(tmp_path):
    df = generate_dataset(n=6, out_dir=tmp_path, img_size=64, seed=0)

    assert (tmp_path / "labels.csv").exists()
    assert df["image_path"][0] == "images/img_00000.png"
    assert set(df["split"]) <= {"train", "val"}
    assert {"lesion_type", "hard_negative", "lesion_area", "lesion_contrast"} <= set(df.columns)

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and len(meta["generator_version"]) == 12

    X, y, masks = load_images(tmp_path / "labels.csv", with_masks=True)
    assert X.shape == (6, 64, 64)
    assert masks.shape == (6, 64, 64)
    assert y.shape == (6,)


def test_generation_reproductible(tmp_path):
    a = generate_dataset(n=4, out_dir=tmp_path / "a", img_size=32, seed=3)
    b = generate_dataset(n=4, out_dir=tmp_path / "b", img_size=32, seed=3)

    pd.testing.assert_frame_equal(a, b)
    img_a = np.array(Image.open(tmp_path / "a" / "images" / "img_00003.png"))
    img_b = np.array(Image.open(tmp_path / "b" / "images" / "img_00003.png"))
    assert np.array_equal(img_a, img_b)


def test_split_train_val_sans_recouvrement(tmp_path):
    generate_dataset(n=60, out_dir=tmp_path, img_size=32, seed=0, val_size=0.25)

    train = load_split(tmp_path / "labels.csv", "train")
    val = load_split(tmp_path / "labels.csv", "val")

    assert len(val) == 15 and len(train) == 45
    assert set(train["image_path"]).isdisjoint(val["image_path"])
    assert val["label"].nunique() == 2


def test_jeu_de_test_et_meme_generateur(tmp_path):
    generate_dataset(n=4, out_dir=tmp_path / "train", img_size=32, seed=0)
    df = generate_dataset(n=5, out_dir=tmp_path / "test", img_size=32, seed=1, split="test")

    assert (df["split"] == "test").all()
    assert len(load_split(tmp_path / "test" / "labels.csv", "test")) == 5
    assert check_same_generator(tmp_path / "train" / "labels.csv", tmp_path / "test" / "labels.csv")


def test_generateur_different_detecte(tmp_path):
    generate_dataset(n=2, out_dir=tmp_path / "a", img_size=32, seed=0)
    generate_dataset(n=2, out_dir=tmp_path / "b", img_size=32, seed=1, split="test")

    meta = json.loads((tmp_path / "b" / "meta.json").read_text(encoding="utf-8"))
    meta["generator_version"] = "ancienne"
    (tmp_path / "b" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert not check_same_generator(tmp_path / "a" / "labels.csv", tmp_path / "b" / "labels.csv")


def test_mesurer_lesion():
    img = np.full((20, 20), 50, dtype=np.uint8)
    img[8:12, 8:12] = 90
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[8:12, 8:12] = 255

    surface, contraste = mesurer_lesion(img, mask)
    assert surface == 16
    assert abs(contraste - 40) < 1e-6
    assert mesurer_lesion(img, np.zeros_like(mask)) == (0, 0.0)


def test_ancien_format_csv(tmp_path):
    """Les CSV de l'ancien notebook ("dataset2_mamo_synthetique/images/...", sans colonne
    split ni métadonnées) doivent encore se charger."""
    generate_dataset(n=10, out_dir=tmp_path, img_size=32, seed=0)

    df = pd.read_csv(tmp_path / "labels.csv")[["image_path", "mask_path", "label"]]
    df["image_path"] = "dataset2_mamo_synthetique/" + df["image_path"]
    df["mask_path"] = "dataset2_mamo_synthetique/" + df["mask_path"]
    df.to_csv(tmp_path / "labels.csv", index=False)

    assert resolve_data_path(df["image_path"][0], tmp_path).exists()

    X, y = load_images(tmp_path / "labels.csv")
    assert X.shape == (10, 32, 32)

    train = load_split(tmp_path / "labels.csv", "train")
    val = load_split(tmp_path / "labels.csv", "val")
    assert len(train) + len(val) == 10
