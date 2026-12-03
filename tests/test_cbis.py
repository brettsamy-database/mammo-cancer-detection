"""Préparation CBIS-DDSM sur un faux mini-dataset qui imite la version JPEG de Kaggle :
CSV d'anomalies avec les anciens chemins DICOM, dossiers jpeg/<series UID>/, masque et crop
rangés dans le même dossier."""

import numpy as np
import pandas as pd
from PIL import Image

from mammo.data.cbis import preparer_cbis
from mammo.data.datasets import load_split
from mammo.evaluation.error_analysis import erreurs_par_groupe

COLONNES = ["patient_id", "breast_density", "left or right breast", "image view", "abnormality id",
            "abnormality type", "assessment", "pathology", "subtlety", "image file path",
            "cropped image file path", "ROI mask file path"]


def _uid(n):
    return f"1.3.6.1.4.1.9590.100.1.2.{n}"


def _faux_cbis(root, n_patientes=12):
    rng = np.random.default_rng(0)
    jpeg, csv = root / "jpeg", root / "csv"
    csv.mkdir(parents=True)
    lignes = {k: [] for k in ("mass_train", "mass_test", "calc_train", "calc_test")}
    compteur = 0

    for i in range(n_patientes):
        split = "test" if i >= n_patientes - 3 else "train"
        for vue in ("CC", "MLO"):
            compteur += 1
            serie_img, serie_roi = _uid(1000 + compteur), _uid(5000 + compteur)

            img = np.zeros((300, 200), dtype=np.uint8)
            img[40:260, 20:160] = rng.integers(60, 120, (220, 140))
            (jpeg / serie_img).mkdir(parents=True)
            Image.fromarray(img).save(jpeg / serie_img / "1-1.jpg")

            masque = np.zeros_like(img)
            masque[100:130, 60:90] = 255
            (jpeg / serie_roi).mkdir(parents=True)
            Image.fromarray(masque).save(jpeg / serie_roi / "1-2.jpg")          # masque : grand
            Image.fromarray(img[100:130, 60:90]).save(jpeg / serie_roi / "1-1.jpg")  # crop : petit

            dossier = f"Mass-{'Training' if split == 'train' else 'Test'}_P_{i:05d}_LEFT_{vue}"
            lignes[f"mass_{split}"].append({
                "patient_id": f"P_{i:05d}", "breast_density": 2, "left or right breast": "LEFT",
                "image view": vue, "abnormality id": 1, "abnormality type": "mass", "assessment": 4,
                "pathology": "MALIGNANT" if i % 2 else "BENIGN", "subtlety": 3,
                "image file path": f"{dossier}/{_uid(1)}/{serie_img}/000000.dcm",
                "cropped image file path": f"{dossier}_1/{_uid(2)}/{serie_roi}/000000.dcm",
                "ROI mask file path": f"{dossier}_1/{_uid(2)}/{serie_roi}/000001.dcm\n",
            })

    noms = {"mass_train": "mass_case_description_train_set.csv",
            "mass_test": "mass_case_description_test_set.csv",
            "calc_train": "calc_case_description_train_set.csv",
            "calc_test": "calc_case_description_test_set.csv"}
    for cle, nom in noms.items():
        df = pd.DataFrame(lignes[cle], columns=COLONNES)
        if cle.startswith("calc"):
            df = df.rename(columns={"breast_density": "breast density"})
        df.to_csv(csv / nom, index=False)


def test_preparation_cbis(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _faux_cbis(raw)

    df = preparer_cbis(raw, out, taille=64, val_size=0.25, workers=1)

    assert len(df) == 24  # 12 patientes x 2 vues
    assert set(df["split"]) == {"train", "val", "test"}
    # une patiente n'est jamais coupée entre train et validation
    par_patiente = df[df["split"] != "test"].groupby("patient_id")["split"].nunique()
    assert (par_patiente == 1).all()
    assert set(df.loc[df["split"] == "test", "split_officiel"]) == {"test"}

    test = load_split(out / "labels.csv", "test")
    img = np.array(Image.open(test["image_path"][0]))
    mask = np.array(Image.open(test["mask_path"][0]))
    assert img.shape == mask.shape == (64, 64)
    assert mask.max() == 255 and 0 < (mask > 0).mean() < 0.2  # le masque, pas le crop
    assert (df["label"] == df["pathology"].eq("MALIGNANT")).all()

    # l'analyse d'erreurs fonctionne sans les colonnes du synthétique
    t = erreurs_par_groupe(df, df["label"], np.ones(len(df), dtype=int))
    assert "toutes les images bénignes" in set(t["groupe"])


def _faux_cbis_jpg_img(root, n_patientes=12):
    """Imite la version Kaggle "jpg_img" : chemins crop / ROI des CSV faux (mauvais UID de
    série), noms de fichiers trompeurs ("cropped-images" pour le masque)."""

    rng = np.random.default_rng(0)
    jpg = root / "jpg_img"
    lignes = []

    for i in range(n_patientes):
        split = "Test" if i >= n_patientes - 3 else "Training"
        for vue in ("CC", "MLO"):
            sujet = f"Mass_{split}_P_{i:05d}_LEFT_{vue}"
            etude_img, serie_img = _uid(100 + i * 10 + len(vue)), _uid(1000 + i * 10 + len(vue))
            etude_roi, serie_roi = _uid(200 + i * 10 + len(vue)), _uid(5000 + i * 10 + len(vue))

            img = np.zeros((300, 200), dtype=np.uint8)
            img[40:260, 20:160] = rng.integers(60, 120, (220, 140))
            d_img = jpg / f"{sujet}-{etude_img}-{serie_img}"
            d_img.mkdir(parents=True)
            Image.fromarray(img).save(d_img / "full-mammogram-images-img_0-1.jpg")

            masque = np.zeros_like(img)
            masque[100:130, 60:90] = 255
            d_roi = jpg / f"{sujet}_1-{etude_roi}-{serie_roi}"
            d_roi.mkdir(parents=True)
            Image.fromarray(masque).save(d_roi / "cropped-images-img_1-2.jpg")
            Image.fromarray(img[100:130, 60:90]).save(d_roi / "cropped-images-img_0-2.jpg")

            faux_roi = f"jpg_img/{sujet}_1-{etude_roi}-{serie_img}/ROI-mask-images-img_1-2.jpg"
            lignes.append({
                "patient_id": f"P_{i:05d}", "breast_density": 2, "left or right breast": "LEFT",
                "image view": vue, "abnormality id": 1, "abnormality type": "mass",
                "assessment": 4, "pathology": "MALIGNANT" if i % 2 else "BENIGN", "subtlety": 3,
                "jpg_fullMammo_img_path": f"jpg_img/{d_img.name}/full-mammogram-images-img_0-1.jpg",
                "jpg_crop_img_path": faux_roi.replace("img_1", "img_0"),
                "jpg_ROI_img_path": faux_roi,
            })

    pd.DataFrame(lignes).to_csv(root / "mass_case(with_jpg_img).csv", index=False)
    calc = pd.DataFrame(columns=list(lignes[0])).rename(columns={"breast_density": "breast density"})
    calc.to_csv(root / "calc_case(with_jpg_img).csv", index=False)


def test_preparation_cbis_jpg_img(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    _faux_cbis_jpg_img(raw)

    df = preparer_cbis(raw, out, taille=64, val_size=0.25, workers=1)

    assert len(df) == 24
    assert set(df["split"]) == {"train", "val", "test"}
    assert (df.loc[df["split"] == "test", "patient_id"].str[-2:].astype(int) >= 9).all()

    mask = np.array(Image.open(out / df["mask_path"][0]))
    assert mask.max() == 255 and 0 < (mask > 0).mean() < 0.2  # le masque, pas le crop


def test_patchs_et_retour_aux_coordonnees_d_origine(tmp_path):
    from mammo.data.patches import boite_masque, preparer_patchs, vers_origine

    raw, out, out_p = tmp_path / "raw", tmp_path / "out", tmp_path / "patchs"
    _faux_cbis_jpg_img(raw)
    preparer_cbis(raw, out, taille=64, val_size=0.25, workers=1)

    df = preparer_patchs(raw, out / "labels.csv", out_p, taille=32, cote_min=40, marge=1.25, workers=1)

    assert len(df) == 24 and set(df["split"]) == {"train", "val", "test"}
    mask = np.array(Image.open(out_p / df["mask_path"][0]))
    assert mask.shape == (32, 32)
    ys, xs = np.nonzero(mask)
    assert abs(ys.mean() - 16) < 3 and abs(xs.mean() - 16) < 3  # lésion au centre du patch

    # boîte de la lésion dans l'image 64 -> coordonnées du JPEG d'origine (lésion en 100:130, 60:90)
    boites = pd.read_csv(out_p / "boites.csv").set_index("nom")
    nom = df["image_source"][0]
    m64 = np.array(Image.open(out / "masks" / f"{nom}.png")) > 0
    haut, bas, gauche, droite = vers_origine(boite_masque(m64), boites.loc[nom].to_dict(), 64)
    assert abs(haut - 100) <= 6 and abs(bas - 130) <= 6 and abs(gauche - 60) <= 6 and abs(droite - 90) <= 6


def test_patchs_facon_unet_etiquettes(tmp_path):
    import torch

    from mammo.data.patches import preparer_patchs
    from mammo.evaluation.pipeline import preparer_patchs_unet

    raw, out, out_p, out_u = tmp_path / "raw", tmp_path / "out", tmp_path / "patchs", tmp_path / "unet"
    _faux_cbis_jpg_img(raw)
    preparer_cbis(raw, out, taille=64, val_size=0.25, workers=1)
    vrais = preparer_patchs(raw, out / "labels.csv", out_p, taille=32, cote_min=40, workers=1)
    boites = pd.read_csv(out_p / "boites.csv").set_index("nom")
    images = load_split(out / "labels.csv", "train")

    # faux U-Net : une zone sur la lésion (même place sur toutes les images) + une fausse zone
    m = np.array(Image.open(images["mask_path"][0])) > 0
    ys, xs = np.nonzero(m)

    class Fixe(torch.nn.Module):
        def forward(self, x):
            out = torch.full((x.shape[0], 1, 64, 64), -10.0)
            out[:, :, ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 10.0
            out[:, :, 2:5, 2:5] = 5.0
            return out

    df = preparer_patchs_unet(images, vrais, boites, Fixe(), torch.device("cpu"), out_u,
                              taille=32, cote_min=40, n_decales=1)

    exactes = df[~df["decale"]]
    assert len(exactes) == 2 * len(images)            # 2 zones par image
    assert len(df) == 2 * len(exactes)                # + 1 copie décalée par zone (train)
    sur_lesion = exactes[exactes["zone_touche_lesion"]]
    assert len(sur_lesion) == len(images)             # la fausse zone ne touche rien
    # étiquette = la lésion touchée est maligne (sinon 0, fausse zone comprise)
    malin = dict(zip(vrais["image_source"], vrais["label"]))
    assert (sur_lesion["label"] == sur_lesion["image_source"].map(malin)).all()
    assert (exactes.loc[~exactes["zone_touche_lesion"], "label"] == 0).all()
