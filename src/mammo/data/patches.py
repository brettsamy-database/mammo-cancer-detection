"""Patchs de lésions à pleine résolution (CBIS-DDSM), pour classer maligne / bénigne.

Pourquoi : sur la mammographie entière réduite à 512 x 512, le classifieur rate surtout les
calcifications et les petites lésions (une microcalcification y fait 1 à 2 pixels). Ici on
découpe, dans le JPEG d'origine (~3000 x 5000), un carré centré sur la lésion :
- côté = max(cote_min, marge x plus grand côté de la lésion) pixels d'origine : une petite
  lésion est vue SANS réduction, une grande masse garde son contour et un peu de contexte ;
- redimensionné en taille x taille ; bords complétés en noir si le carré sort de l'image.

Le pipeline complet (pipeline.py) fait pareil avec la zone proposée par le U-Net au lieu du
vrai masque : decouper_patch sert aux deux, et boites.csv permet de repasser des coordonnées
de l'image 512 aux coordonnées du JPEG d'origine.

Sorties dans out_dir :
    patches/<image>_<n>.png, masks/<image>_<n>.png   un patch (et son masque) par anomalie
    labels.csv     une ligne par anomalie, colonnes compatibles avec load_split / evaluate.py
    boites.csv     par mammographie : JPEG source et recadrage utilisé pour l'image 512
    meta.json
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from mammo.data.cbis import boite_sein, lire_cas_resolus, masquer_hors_sein, nom_image

Image.MAX_IMAGE_PIXELS = None


# --------------------------------------------------------------------------- géométrie

def carre_autour(boite, cote_min=256, marge=1.25):
    """(haut, gauche, cote) du carré centré sur boite = (haut, bas, gauche, droite)."""

    haut, bas, gauche, droite = boite
    cote = int(max(cote_min, marge * max(bas - haut, droite - gauche)))
    cy, cx = (haut + bas) // 2, (gauche + droite) // 2

    return cy - cote // 2, cx - cote // 2, cote


def decouper_patch(arr, haut, gauche, cote, taille, resample=Image.LANCZOS):
    """Carré (haut, gauche, cote) de arr, complété en noir hors de l'image, en taille x taille."""

    out = np.zeros((cote, cote), dtype=arr.dtype)
    h, w = arr.shape
    y0, x0 = max(0, haut), max(0, gauche)
    y1, x1 = min(h, haut + cote), min(w, gauche + cote)

    if y1 > y0 and x1 > x0:
        out[y0 - haut:y1 - haut, x0 - gauche:x1 - gauche] = arr[y0:y1, x0:x1]

    return np.array(Image.fromarray(out).resize((taille, taille), resample))


def boite_masque(mask):
    """(haut, bas, gauche, droite) des pixels non nuls, None si le masque est vide."""

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None

    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def recadrage_512(img):
    """Recadrage appliqué par preparer_image (cbis.py) : boîte du sein dans le JPEG d'origine.
    Avec la mise au carré, il permet de repasser des coordonnées 512 aux coordonnées d'origine."""

    haut, bas, gauche, droite = boite_sein(masquer_hors_sein(img))
    return {"box_haut": int(haut), "box_gauche": int(gauche),
            "box_h": int(bas - haut), "box_w": int(droite - gauche)}


def vers_origine(boite_512, recadrage, taille_512):
    """Boîte (haut, bas, gauche, droite) dans l'image taille_512 -> même boîte dans le JPEG
    d'origine (inverse du recadrage, de la mise au carré et du redimensionnement)."""

    c = max(recadrage["box_h"], recadrage["box_w"])
    echelle = c / taille_512
    dy = recadrage["box_haut"] - (c - recadrage["box_h"]) // 2
    dx = recadrage["box_gauche"] - (c - recadrage["box_w"]) // 2
    haut, bas, gauche, droite = boite_512

    return (int(haut * echelle + dy), int(bas * echelle + dy),
            int(gauche * echelle + dx), int(droite * echelle + dx))


# --------------------------------------------------------------------------- préparation

def _patchs_image(tache):
    """Une mammographie : ses patchs d'anomalies + son recadrage 512. Fonction de module pour
    le multiprocessing Windows. tache = (nom, jpeg image, [(n, jpeg masque)], out_dir, taille,
    cote_min, marge)."""

    nom, src, masques, out_dir, taille, cote_min, marge = tache
    out_dir = Path(out_dir)

    try:
        img = np.array(Image.open(src).convert("L"))
        res = {"nom": nom, "ok": True, "recadrage": recadrage_512(img), "patchs": []}

        for n, chemin in masques:
            mk = Image.open(chemin).convert("L")
            if mk.size != (img.shape[1], img.shape[0]):
                mk = mk.resize((img.shape[1], img.shape[0]), Image.NEAREST)
            mk = np.array(mk) > 127

            boite = boite_masque(mk)
            if boite is None:
                res["patchs"].append({"n": n, "ok": False})
                continue

            haut, gauche, cote = carre_autour(boite, cote_min, marge)
            patch = decouper_patch(img, haut, gauche, cote, taille)
            mpatch = decouper_patch(mk.astype(np.uint8) * 255, haut, gauche, cote, taille, Image.NEAREST)

            Image.fromarray(patch).save(out_dir / "patches" / f"{nom}_{n}.png")
            Image.fromarray(mpatch).save(out_dir / "masks" / f"{nom}_{n}.png")
            res["patchs"].append({"n": n, "ok": True, "cote_origine": cote,
                                  "lesion_h": int(boite[1] - boite[0]), "lesion_w": int(boite[3] - boite[2]),
                                  # position de la lésion dans le JPEG d'origine (patchs façon U-Net)
                                  "les_haut": int(boite[0]), "les_bas": int(boite[1]),
                                  "les_gauche": int(boite[2]), "les_droite": int(boite[3])})

        return res

    except Exception as e:  # une image illisible ne doit pas arrêter les autres
        return {"nom": nom, "ok": False, "erreur": f"{type(e).__name__}: {e}"}


def preparer_patchs(raw_dir, images_csv, out_dir, taille=256, cote_min=256, marge=1.25, workers=4,
                    limite=None):
    """Patchs de toutes les anomalies. Le split vient de images_csv (labels.csv des images
    512) : une patiente reste dans la même partie train / val / test que pour le classifieur
    d'images entières, et les images retirées (patientes en double) le restent."""

    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    (out_dir / "patches").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    images = pd.read_csv(images_csv)
    images["nom"] = images["image_path"].map(lambda p: Path(p).stem)
    split = dict(zip(images["nom"], images["split"]))

    cas = lire_cas_resolus(raw_dir)
    cas["nom"] = [nom_image(*t) for t in zip(cas["split_officiel"], cas["patient_id"],
                                             cas["left_or_right_breast"], cas["image_view"])]
    cas = cas[cas["nom"].isin(split)].copy()
    cas["split"] = cas["nom"].map(split)
    cas["n"] = cas.groupby("nom").cumcount() + 1  # numéro de l'anomalie dans l'image

    if limite:  # essai rapide : quelques images de chaque partie
        noms = pd.concat([g.drop_duplicates("nom").head(limite) for _, g in cas.groupby("split")])["nom"]
        cas = cas[cas["nom"].isin(set(noms))]

    taches = [(nom, str(g["jpeg_image"].iloc[0]), [(int(n), str(m)) for n, m in zip(g["n"], g["jpeg_masque"])],
               str(out_dir), taille, cote_min, marge) for nom, g in cas.groupby("nom")]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(tqdm(ex.map(_patchs_image, taches, chunksize=4), total=len(taches), desc="patchs"))
    else:
        res = [_patchs_image(t) for t in tqdm(taches, desc="patchs")]

    infos, boites, echecs = {}, [], 0
    for (nom, src, *_), r in zip(taches, res):
        if not r["ok"]:
            print(f"  échec {src} : {r.get('erreur')}")
            echecs += 1
            continue
        boites.append({"nom": nom, "source": src, **r["recadrage"]})
        for p in r["patchs"]:
            if p["ok"]:
                infos[(nom, p["n"])] = p
            else:
                echecs += 1

    lignes = []
    for _, a in cas.iterrows():
        p = infos.get((a["nom"], a["n"]))
        if p is None:
            continue
        lignes.append({
            "image_path": f"patches/{a['nom']}_{a['n']}.png",
            "mask_path": f"masks/{a['nom']}_{a['n']}.png",
            "label": int(a["pathology"] == "MALIGNANT"),
            "image_source": a["nom"],
            "patient_id": a["patient_id"],
            "side": a["left_or_right_breast"].lower(),
            "view": a["image_view"],
            "lesion_type": a["lesion_type"],
            "pathology": a["pathology"],
            "subtlety": int(a["subtlety"]),
            "assessment": int(a["assessment"]),
            "breast_density": int(a["breast_density"]),
            "lesion_h": p["lesion_h"], "lesion_w": p["lesion_w"], "cote_origine": p["cote_origine"],
            "les_haut": p["les_haut"], "les_bas": p["les_bas"],
            "les_gauche": p["les_gauche"], "les_droite": p["les_droite"],
            "split": a["split"],
        })

    df = pd.DataFrame(lignes)
    df.to_csv(out_dir / "labels.csv", index=False)
    pd.DataFrame(boites).to_csv(out_dir / "boites.csv", index=False)

    meta = {
        "source": "CBIS-DDSM (JPEG Kaggle), patchs de lésions à pleine résolution",
        "raw_dir": str(raw_dir), "images_csv": str(images_csv),
        "img_size": taille, "cote_min": cote_min, "marge": marge,
        # lu par check_same_generator : train/val et test viennent du même labels.csv
        "generator_version": f"cbis-ddsm-patchs-{taille}-{cote_min}-{marge}",
        "n_patchs": int(len(df)), "echecs": echecs,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return df
