"""Préparation de CBIS-DDSM (version JPEG de Kaggle) au même format que le synthétique.

Données brutes attendues dans data/raw/cbis-ddsm/ (dézippées telles quelles, n'importe où
dans ce dossier) :

    csv/mass_case_description_train_set.csv   une ligne par ANOMALIE (pas par image)
    csv/mass_case_description_test_set.csv
    csv/calc_case_description_train_set.csv
    csv/calc_case_description_test_set.csv
    csv/dicom_info.csv                         (facultatif) type de chaque JPEG
    jpeg/<SeriesInstanceUID>/1-xxx.jpg         une série DICOM = un dossier

Les colonnes "image file path" et "ROI mask file path" des CSV donnent encore les anciens
chemins DICOM ("Mass-Training_P_00001_LEFT_CC/<study UID>/<series UID>/000000.dcm") :
on retrouve le dossier jpeg/ grâce à l'UID de la série.

Résultat dans data/processed/cbis-ddsm/ :

    images/<cle>.png, masks/<cle>.png    sein recadré, mis au carré, redimensionné (size x size)
    labels.csv                           une ligne par IMAGE, colonnes compatibles avec
                                         load_split / images_from_df / erreurs_par_groupe
    meta.json

Choix importants (voir aussi data/README.md) :
- label = 1 si au moins une anomalie de l'image est MALIGNANT, 0 sinon (BENIGN ou
  BENIGN_WITHOUT_CALLBACK). CBIS-DDSM ne contient PAS d'images saines : la tâche est
  "lésion maligne ou bénigne", plus difficile que "cancer ou rien" sur le synthétique.
- masque = union des ROI de TOUTES les anomalies de l'image (bénignes comprises) : c'est
  la localisation des lésions, pour le U-Net.
- une même mammographie apparaît dans le CSV "mass" ET dans le CSV "calc" quand elle a
  les deux types d'anomalie : on fusionne par (patient, côté, vue, split officiel).
- split : le test officiel de CBIS-DDSM devient "test" ; la validation est tirée dans le
  train officiel en groupant par patiente (ses vues CC et MLO restent du même côté).
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None  # mammographies de ~ 3000 x 5000 pixels : pas une "bombe"

CSV_CAS = {
    ("mass", "train"): "mass_case_description_train_set.csv",
    ("mass", "test"): "mass_case_description_test_set.csv",
    ("calcifications", "train"): "calc_case_description_train_set.csv",
    ("calcifications", "test"): "calc_case_description_test_set.csv",
}

UID = re.compile(r"^\d+(\.\d+){5,}$")  # 1.3.6.1.4.1.9590.100.1.2....

# Autre version Kaggle (format "jpg_img") : 2 CSV d'anomalies avec chemins JPEG directs
CSV_JPG_IMG = {
    "mass": "mass_case(with_jpg_img).csv",
    "calcifications": "calc_case(with_jpg_img).csv",
}


# --------------------------------------------------------------------------- lecture

def trouver_fichier(root, nom):
    """Premier fichier `nom` trouvé sous root (le zip Kaggle peut ajouter des sous-dossiers)."""

    trouves = sorted(Path(root).rglob(nom))
    return trouves[0] if trouves else None


def trouver_dossier_jpeg(root):

    for d in sorted(Path(root).rglob("jpeg")):
        if d.is_dir():
            return d

    raise FileNotFoundError(f"Pas de dossier jpeg/ sous {root} : voir data/README.md")


def lire_cas(root):
    """Les 4 CSV de description concaténés, colonnes harmonisées (une ligne par anomalie)."""

    tables = []

    for (type_lesion, split), nom in CSV_CAS.items():
        chemin = trouver_fichier(root, nom)
        if chemin is None:
            raise FileNotFoundError(f"{nom} introuvable sous {root} : voir data/README.md")

        df = pd.read_csv(chemin)
        # "breast_density" dans mass_*, "breast density" dans calc_* : on harmonise
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["lesion_type"] = type_lesion
        df["split_officiel"] = split
        tables.append(df)

    cas = pd.concat(tables, ignore_index=True)

    for col in ("image_file_path", "roi_mask_file_path", "cropped_image_file_path"):
        cas[col] = cas[col].astype(str).str.strip()

    cas["pathology"] = cas["pathology"].str.strip().str.upper()
    cas["left_or_right_breast"] = cas["left_or_right_breast"].str.strip().str.upper()
    cas["image_view"] = cas["image_view"].str.strip().str.upper()

    return cas


def lire_types_jpeg(root):
    """{ "<series UID>/<fichier>.jpg": SeriesDescription } d'après dicom_info.csv, s'il existe."""

    chemin = trouver_fichier(root, "dicom_info.csv")
    if chemin is None:
        return {}

    info = pd.read_csv(chemin, usecols=["image_path", "SeriesDescription"]).dropna()
    cles = info["image_path"].map(lambda p: "/".join(Path(p).parts[-2:]))

    return dict(zip(cles, info["SeriesDescription"].str.strip().str.lower()))


def dossier_serie(chemin_dicom, jpeg_dir):
    """Dossier jpeg/<UID> correspondant à un ancien chemin DICOM des CSV (None si absent).
    On essaie chaque UID du chemin en partant de la fin : le dossier est celui de la série."""

    for partie in reversed(re.split(r"[\\/]", chemin_dicom)):
        if UID.match(partie) and (jpeg_dir / partie).is_dir():
            return jpeg_dir / partie

    return None


def _pixels(p):
    with Image.open(p) as im:
        return im.size[0] * im.size[1]


def jpeg_mammographie(chemin_dicom, jpeg_dir):

    dossier = dossier_serie(chemin_dicom, jpeg_dir)
    if dossier is None:
        return None

    jpgs = sorted(dossier.glob("*.jpg"))
    return max(jpgs, key=_pixels) if jpgs else None


def jpeg_masque(ligne, jpeg_dir, types):
    """JPEG du masque de ROI d'une anomalie.

    Dans la version Kaggle, le masque et l'image recadrée (crop) sont souvent rangés dans le
    même dossier, parfois inversés entre les colonnes du CSV. On rassemble les JPEG des deux
    dossiers et on prend celui que dicom_info.csv décrit comme "ROI mask images" ; sans cette
    information, le plus grand (le masque a la taille de la mammographie, le crop est petit).
    """

    candidats = []
    for col in ("roi_mask_file_path", "cropped_image_file_path"):
        dossier = dossier_serie(ligne[col], jpeg_dir)
        if dossier is not None:
            candidats += sorted(dossier.glob("*.jpg"))

    candidats = sorted(set(candidats))
    if not candidats:
        return None

    masques = [p for p in candidats if "mask" in types.get(f"{p.parent.name}/{p.name}", "")]

    return masques[0] if masques else max(candidats, key=_pixels)


# --------------------------------------------------------------------------- format "jpg_img"

def est_format_jpg_img(root):
    return all(trouver_fichier(root, nom) is not None for nom in CSV_JPG_IMG.values())


def _prefixe_dossier(nom):
    """'Calc_Training_P_00005_RIGHT_CC_1-<study UID>-<series UID>' -> sujet + UID d'étude."""
    return "-".join(nom.split("-")[:2])


def lire_cas_jpg_img(root):
    """Version Kaggle "jpg_img" : mass_case(with_jpg_img).csv + calc_case(with_jpg_img).csv,
    une ligne par anomalie, train et test officiels mélangés (le split est dans le nom du
    dossier : Mass_Training_..., Calc_Test_...), JPEG dans jpg_img/<sujet>-<étude>-<série>/.

    Pièges de cette version, vérifiés sur le dataset :
    - les colonnes jpg_crop_img_path / jpg_ROI_img_path pointent vers des dossiers qui
      n'existent pas (l'UID de série est celui de la mammographie complète). Le bon dossier
      a le même préfixe <sujet>-<UID d'étude> : il est unique pour chaque anomalie.
    - les noms de fichiers ("ROI-mask-images", "cropped-images") ne disent pas de façon fiable
      lequel est le masque : le masque est le plus grand JPEG (taille de la mammographie),
      le crop est petit.

    Renvoie le même tableau que lire_cas, avec en plus jpeg_image / jpeg_masque résolus.
    """

    jpg_dir = trouver_fichier(root, CSV_JPG_IMG["mass"]).parent
    dossiers = {}
    for d in (jpg_dir / "jpg_img").iterdir():
        if d.is_dir():
            dossiers[_prefixe_dossier(d.name)] = d

    tables = []
    for type_lesion, nom in CSV_JPG_IMG.items():
        df = pd.read_csv(trouver_fichier(root, nom))
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["lesion_type"] = type_lesion
        tables.append(df)

    cas = pd.concat(tables, ignore_index=True)

    split = cas["jpg_fullmammo_img_path"].str.extract(r"_(Training|Test)_", expand=False)
    if split.isna().any():
        raise ValueError(f"{split.isna().sum()} chemins sans _Training_ / _Test_ : split officiel inconnu")
    cas["split_officiel"] = split.map({"Training": "train", "Test": "test"})

    def image(p):
        chemin = jpg_dir / str(p).strip()
        return chemin if chemin.is_file() else None

    def masque(p):
        dossier = dossiers.get(_prefixe_dossier(Path(str(p).strip()).parent.name))
        jpgs = sorted(dossier.glob("*.jpg")) if dossier is not None else []
        return max(jpgs, key=_pixels) if jpgs else None

    cas["jpeg_image"] = [image(p) for p in tqdm(cas["jpg_fullmammo_img_path"], desc="images")]
    cas["jpeg_masque"] = [masque(p) for p in tqdm(cas["jpg_roi_img_path"], desc="masques")]

    cas["pathology"] = cas["pathology"].str.strip().str.upper()
    cas["left_or_right_breast"] = cas["left_or_right_breast"].str.strip().str.upper()
    cas["image_view"] = cas["image_view"].str.strip().str.upper()

    return cas


# --------------------------------------------------------------------------- images

def zone_sein(img, seuil=20, reduction=8, bord=0.02):
    """Masque booléen (taille réduite) du sein : plus grande composante plus claire que le fond.
    Une bande de `bord` sur chaque côté est ignorée : les bandes blanches du bord du film
    touchent souvent le sein et le relieraient aux étiquettes."""

    petit = img[::reduction, ::reduction] > seuil
    by, bx = max(1, int(bord * petit.shape[0])), max(1, int(bord * petit.shape[1]))
    petit[:by], petit[-by:], petit[:, :bx], petit[:, -bx:] = False, False, False, False

    etiquettes, n = ndi.label(petit)
    if n == 0:
        return None

    tailles = ndi.sum(petit, etiquettes, range(1, n + 1))
    return etiquettes == np.argmax(tailles) + 1


def masquer_hors_sein(img, reduction=8):
    """Met à zéro ce qui n'est pas le sein (étiquettes, bords du film à l'intérieur de la boîte)."""

    zone = zone_sein(img, reduction=reduction)
    if zone is None:
        return img

    zone = ndi.binary_fill_holes(ndi.binary_dilation(zone, iterations=2))
    plein = np.repeat(np.repeat(zone, reduction, 0), reduction, 1)[:img.shape[0], :img.shape[1]]
    out = np.zeros_like(img)
    out[:plein.shape[0], :plein.shape[1]] = np.where(plein, img[:plein.shape[0], :plein.shape[1]], 0)

    return out


def boite_sein(img, seuil=20, reduction=8, marge=0.02):
    """(haut, bas, gauche, droite) du sein : plus grande composante plus claire que le fond,
    calculée sur une version réduite (rapide), avec une petite marge. Enlève le fond noir,
    les étiquettes et les bords du film qui ne touchent pas le sein."""

    zone = zone_sein(img, seuil=seuil, reduction=reduction)
    if zone is None:
        return 0, img.shape[0], 0, img.shape[1]

    ys, xs = np.nonzero(zone)

    m = int(marge * max(img.shape))
    haut = max(0, ys.min() * reduction - m)
    bas = min(img.shape[0], (ys.max() + 1) * reduction + m)
    gauche = max(0, xs.min() * reduction - m)
    droite = min(img.shape[1], (xs.max() + 1) * reduction + m)

    return haut, bas, gauche, droite


def au_carre(arr):
    """Complète avec du noir pour obtenir un carré (pas de déformation au redimensionnement)."""

    h, w = arr.shape
    c = max(h, w)
    out = np.zeros((c, c), dtype=arr.dtype)
    y0, x0 = (c - h) // 2, (c - w) // 2
    out[y0:y0 + h, x0:x0 + w] = arr

    return out


def preparer_image(tache):
    """Une mammographie : recadrage sur le sein, union des masques, carré, redimensionnement,
    écriture des deux PNG. Fonction de module (pas de lambda) pour le multiprocessing Windows.

    tache = (chemin jpeg image, [chemins jpeg masques], png image, png masque, taille)
    Renvoie un dict de contrôle (surface de la lésion, masques redimensionnés, erreur éventuelle).
    """

    src, masques, dst_img, dst_mask, taille = tache

    try:
        img = np.array(Image.open(src).convert("L"))
        union = np.zeros(img.shape, dtype=bool)
        masques_redim = masques_rejetes = 0

        for m in masques:
            mk = Image.open(m).convert("L")
            a = np.array(mk)
            if ((a > 30) & (a < 225)).mean() > 0.02:
                # niveaux de gris : c'est un crop pris pour un masque, on ne l'utilise pas
                masques_rejetes += 1
                continue
            if mk.size != (img.shape[1], img.shape[0]):
                # rare : masque d'une autre copie de la même vue (CSV mass / calc)
                mk = mk.resize((img.shape[1], img.shape[0]), Image.NEAREST)
                masques_redim += 1
            union |= np.array(mk) > 127

        img = masquer_hors_sein(img)
        haut, bas, gauche, droite = boite_sein(img)
        img = au_carre(img[haut:bas, gauche:droite])
        union = au_carre(union[haut:bas, gauche:droite].astype(np.uint8) * 255)

        Image.fromarray(img).resize((taille, taille), Image.LANCZOS).save(dst_img)
        mask_out = Image.fromarray(union).resize((taille, taille), Image.BILINEAR)
        mask_out = Image.fromarray((np.array(mask_out) > 127).astype(np.uint8) * 255)
        mask_out.save(dst_mask)

        return {"ok": True, "lesion_area": int((np.array(mask_out) > 0).sum()),
                "masques_redimensionnes": masques_redim, "masques_rejetes": masques_rejetes}

    except Exception as e:  # une image illisible ne doit pas arrêter les 3000 autres
        return {"ok": False, "erreur": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- tableau

def nom_image(split_officiel, patient, cote, vue):
    """Nom de fichier (sans extension) d'une mammographie préparée."""
    return f"{split_officiel}_{patient}_{cote}_{vue}"


def lire_cas_resolus(raw_dir):
    """Les anomalies des CSV (une ligne chacune) avec leurs JPEG d'image et de masque
    retrouvés (colonnes jpeg_image, jpeg_masque), quel que soit le format Kaggle."""

    raw_dir = Path(raw_dir)

    if est_format_jpg_img(raw_dir):
        print("Format Kaggle 'jpg_img' détecté (mass_case / calc_case (with_jpg_img).csv)")
        cas = lire_cas_jpg_img(raw_dir)
    else:
        jpeg_dir = trouver_dossier_jpeg(raw_dir)
        types = lire_types_jpeg(raw_dir)
        if not types:
            print("dicom_info.csv absent : le masque de chaque anomalie sera le plus grand JPEG de sa série")
        cas = lire_cas(raw_dir)
        cas["jpeg_image"] = [jpeg_mammographie(p, jpeg_dir) for p in tqdm(cas["image_file_path"], desc="images")]
        cas["jpeg_masque"] = [jpeg_masque(ligne, jpeg_dir, types)
                              for _, ligne in tqdm(cas.iterrows(), total=len(cas), desc="masques")]

    print(f"{len(cas)} anomalies dans les CSV ({cas['pathology'].value_counts().to_dict()})")

    manquants = cas["jpeg_image"].isna() | cas["jpeg_masque"].isna()
    if manquants.any():
        print(f"{manquants.sum()} anomalies sans JPEG d'image ou de masque retrouvé : ignorées")

    return cas[~manquants].reset_index(drop=True)


def regrouper_par_image(cas):
    """Une ligne par mammographie (patient, côté, vue, split officiel) avec la liste de ses
    masques, son label (au moins une anomalie maligne) et des métadonnées pour l'analyse."""

    cas = cas.copy()
    cas["maligne"] = cas["pathology"].eq("MALIGNANT")
    cle = ["split_officiel", "patient_id", "left_or_right_breast", "image_view"]
    lignes = []

    for (split, patient, cote, vue), g in cas.groupby(cle, sort=True):
        malignes = g[g["maligne"]]
        ref = malignes if len(malignes) else g  # métadonnées des lésions qui décident du label
        nom = nom_image(split, patient, cote, vue)

        lignes.append({
            "image_path": f"images/{nom}.png",
            "mask_path": f"masks/{nom}.png",
            "label": int(len(malignes) > 0),
            "side": cote.lower(),
            "view": vue,
            "patient_id": patient,
            "lesion_type": "+".join(sorted(g["lesion_type"].unique())),
            "pathology": "+".join(sorted(g["pathology"].unique())),
            "n_abnormalities": len(g),
            "subtlety": int(ref["subtlety"].min()),        # 1 = très subtile ... 5 = évidente
            "assessment": int(ref["assessment"].max()),    # BI-RADS donné par le radiologue
            "breast_density": int(g["breast_density"].iloc[0]),
            "split_officiel": split,
            "_source": str(g["jpeg_image"].iloc[0]),
            "_masques": sorted({str(p) for p in g["jpeg_masque"]}),
        })

    return pd.DataFrame(lignes)


def assigner_split_cbis(df, val_size=0.2, seed=0):
    """test officiel -> "test" ; train officiel -> "train" / "val", stratifié sur le label et
    groupé par patiente. Les patientes aussi présentes dans le test officiel sont retirées du
    train (sinon le modèle aurait vu la même personne)."""

    df = df.copy()
    patientes_test = set(df.loc[df["split_officiel"] == "test", "patient_id"])
    en_double = (df["split_officiel"] == "train") & df["patient_id"].isin(patientes_test)

    if en_double.any():
        print(f"{df.loc[en_double, 'patient_id'].nunique()} patientes à la fois dans le train et le "
              f"test officiels : leurs {en_double.sum()} images de train sont retirées")
    df = df[~en_double].reset_index(drop=True)

    df["split"] = np.where(df["split_officiel"] == "test", "test", "train")
    train = df.index[df["split"] == "train"]

    n_plis = max(2, round(1 / val_size))
    plis = StratifiedGroupKFold(n_splits=n_plis, shuffle=True, random_state=seed)
    _, idx_val = next(plis.split(train, df.loc[train, "label"], groups=df.loc[train, "patient_id"]))
    df.loc[train[idx_val], "split"] = "val"

    return df


def preparer_cbis(raw_dir, out_dir, taille=512, val_size=0.2, seed=0, workers=4, limite=None):
    """Pipeline complet : lecture des CSV, appariement des JPEG, PNG + labels.csv + meta.json."""

    raw_dir, out_dir = Path(raw_dir), Path(out_dir)

    df = regrouper_par_image(lire_cas_resolus(raw_dir))
    df = assigner_split_cbis(df, val_size=val_size, seed=seed)

    if limite:  # essai rapide : quelques images de chaque partie
        df = pd.concat([g.head(limite) for _, g in df.groupby("split")], ignore_index=True)

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    taches = [(row["_source"], row["_masques"], str(out_dir / row["image_path"]),
               str(out_dir / row["mask_path"]), taille) for _, row in df.iterrows()]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(tqdm(ex.map(preparer_image, taches, chunksize=4), total=len(taches), desc="PNG"))
    else:
        res = [preparer_image(t) for t in tqdm(taches, desc="PNG")]

    ok = np.array([r["ok"] for r in res])
    for row, r in zip(df.itertuples(), res):
        if not r["ok"]:
            print(f"  échec {row._source} : {r['erreur']}")

    df["lesion_area"] = [r.get("lesion_area", 0) for r in res]
    df = df[ok].drop(columns=["_source", "_masques"]).reset_index(drop=True)
    df.to_csv(out_dir / "labels.csv", index=False)

    meta = {
        "source": "CBIS-DDSM (JPEG Kaggle)",
        "raw_dir": str(raw_dir),
        "img_size": taille,
        "seed": seed,
        "val_size": val_size,
        # lu par check_same_generator : train/val et test viennent du même labels.csv
        "generator_version": f"cbis-ddsm-{taille}",
        "n_images": int(len(df)),
        "echecs": int((~ok).sum()),
        "masques_redimensionnes": int(sum(r.get("masques_redimensionnes", 0) for r in res)),
        "masques_rejetes": int(sum(r.get("masques_rejetes", 0) for r in res)),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return df
