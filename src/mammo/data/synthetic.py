"""Génération de mammographies synthétiques (images + masques de lésion + labels).

Code repris de medical_like_images_for_cancer_detection.ipynb.
Les modifications par rapport au notebook sont signalées par "# Correction :".
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from random import choice, randint, random

import numpy as np
import numpy.random as npr
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from mammo.utils.seed import set_seed


def masque(size=512, side="right"):

    masque_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(masque_img)

    if side == "right":

        # Ellipse principale : sein plus petit et attaché au bord droit
        draw.ellipse(
            (
                int(size * 0.30),
                int(size * 0.12),
                int(size * 1.15),
                int(size * 0.90)
            ),
            fill=255
        )

        # Lobe inférieur plus discret
        draw.ellipse(
            (
                int(size * 0.36),
                int(size * 0.42),
                int(size * 1.05),
                int(size * 0.98)
            ),
            fill=220
        )

        # Partie antérieure plus petite pour éviter le bout trop rond
        draw.ellipse(
            (
                int(size * 0.22),
                int(size * 0.38),
                int(size * 0.46),
                int(size * 0.64)
            ),
            fill=200
        )

    else:

        draw.ellipse(
            (
                -int(size * 0.15),
                int(size * 0.12),
                int(size * 0.70),
                int(size * 0.90)
            ),
            fill=255
        )

        draw.ellipse(
            (
                -int(size * 0.05),
                int(size * 0.42),
                int(size * 0.64),
                int(size * 0.98)
            ),
            fill=220
        )

        draw.ellipse(
            (
                int(size * 0.54),
                int(size * 0.38),
                int(size * 0.78),
                int(size * 0.64)
            ),
            fill=200
        )

    masque_img = masque_img.filter(
        ImageFilter.GaussianBlur(radius=size * 0.010)
    )

    return masque_img


def filaments_mammaires(masque_img, size=512, side="right", nb_filaments=None):

    if nb_filaments is None:
        nb_filaments = randint(45, 85)

    layer = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(layer)

    for _ in range(nb_filaments):

        points = []

        if side == "right":
            x0 = randint(int(size * 0.45), int(size * 0.98))
            direction = -1
        else:
            x0 = randint(int(size * 0.02), int(size * 0.55))
            direction = 1

        y0 = randint(int(size * 0.12), int(size * 0.90))

        longueur = randint(
            int(size * 0.12),
            int(size * 0.42)
        )

        courbure = np.random.uniform(-0.18, 0.18)
        nb_points = randint(6, 10)

        for k in range(nb_points):

            t = k / (nb_points - 1)

            x = x0 + direction * int(longueur * t)

            y = y0 + int(
                courbure * longueur * np.sin(t * np.pi)
                + np.random.normal(0, size * 0.004)
            )

            x = int(np.clip(x, 0, size - 1))
            y = int(np.clip(y, 0, size - 1))

            points.append((x, y))

        intensite = randint(90, 110)

        draw.line(
            points,
            fill=intensite,
            width=1
        )

    layer = layer.filter(
        ImageFilter.GaussianBlur(
            radius=np.random.uniform(size * 0.0025, size * 0.006)
        )
    )

    filaments_np = np.array(layer).astype(np.float32)

    masque_np = np.array(masque_img).astype(np.float32) / 255.0

    filaments_np = filaments_np * masque_np

    return filaments_np


def bruit_lisse(size, low_res=32, blur=3):

    noise = npr.normal(0, 1, (low_res, low_res))

    noise = (noise - noise.min()) / (noise.max() - noise.min())
    noise = (noise * 255).astype(np.uint8)

    noise_img = Image.fromarray(noise)

    noise_img = noise_img.resize(
        (size, size),
        resample=Image.BICUBIC
    )

    noise_img = noise_img.filter(
        ImageFilter.GaussianBlur(radius=blur)
    )

    arr = np.array(noise_img).astype(np.float32)

    arr = (arr - arr.mean()) / (arr.std() + 1e-8)

    return arr


def texture(masque_img, size=512, side="right"):

    masque_np = np.array(masque_img).astype(np.float32) / 255.0

    # Bruit fin très modéré
    bruit_fin = npr.normal(
        loc=0,
        scale=2.0,
        size=(size, size)
    )

    # Gradient global
    x = np.linspace(0, 1, size)
    gradient = np.tile(x, (size, 1))

    if random() < 0.5:
        gradient = np.fliplr(gradient)

    # Bruits lisses, mais plus faibles
    nuage_large = bruit_lisse(
        size=size,
        low_res=16,
        blur=size * 0.020
    )

    nuage_moyen = bruit_lisse(
        size=size,
        low_res=32,
        blur=size * 0.012
    )

    nuage_fin = bruit_lisse(
        size=size,
        low_res=64,
        blur=size * 0.006
    )

    # Tissu plus clair, mais moins contrasté
    tissue = (
        52
        + 28 * gradient
        + 5 * nuage_large
        + 3 * nuage_moyen
        + 1.2 * nuage_fin
        + bruit_fin
    )

    # Zones denses normales : moins nombreuses et moins blanches
    couche_dense = np.zeros((size, size), dtype=np.float32)

    # Correction : grille calculée une seule fois (elle était recréée à chaque blob)
    yy, xx = np.ogrid[:size, :size]

    for _ in range(randint(8, 18)):

        marge = int(size * 0.08)

        cx = randint(marge, size - marge)
        cy = randint(marge, size - marge)

        radius = randint(
            max(3, int(size * 0.020)),
            max(5, int(size * 0.070))
        )

        intensite = randint(5, 14)

        blob = np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius ** 2)
        )

        couche_dense += intensite * blob

    tissue += couche_dense

    # Fibres plus visibles
    filaments = filaments_mammaires(
        masque_img=masque_img,
        size=size,
        side=side,
        nb_filaments=randint(45, 85)
    )

    tissue += filaments * np.random.uniform(0.55, 0.90)

    # Application du masque
    image = tissue * masque_np

    # Variation globale modérée
    image = image * np.random.uniform(0.95, 1.12)

    image = np.clip(image, 0, 255)

    image_pil = Image.fromarray(image.astype(np.uint8))

    # Très léger flou uniquement parfois
    if random() < 0.10:
        image_pil = image_pil.filter(
            ImageFilter.GaussianBlur(radius=np.random.uniform(0.10, 0.25))
        )

    return image_pil


def bruit_gaussien(im, sigma=5):

    arr = np.array(im).astype(np.float32)
    bruit = npr.normal(0, sigma, arr.shape)
    arr += bruit
    arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def artefact(im, side=None):

    size = im.size[0]
    draw = ImageDraw.Draw(im)

    # Petit marqueur technique hors sein
    if random() < 0.20:

        # Correction : le marqueur était toujours en haut à gauche, donc SUR le sein
        # quand side == "left". On le place du côté opposé au sein.
        if side == "left":
            x = randint(int(size * 0.80), size - 5 - int(size * 0.08))
        else:
            x = randint(5, int(size * 0.20))
        y = randint(5, int(size * 0.18))

        largeur = randint(
            int(size * 0.03),
            int(size * 0.08)
        )

        hauteur = randint(
            int(size * 0.008),
            int(size * 0.02)
        )

        draw.rectangle(
            (x, y, x + largeur, y + hauteur),
            fill=randint(120, 180)
        )

    # Très rares petites traces, pas de longues lignes
    if random() < 0.10:

        x1 = randint(0, size - 1)
        y1 = randint(0, size - 1)

        longueur = randint(
            int(size * 0.03),
            int(size * 0.08)
        )

        x2 = int(np.clip(x1 + randint(-longueur, longueur), 0, size - 1))
        y2 = int(np.clip(y1 + randint(-longueur, longueur), 0, size - 1))

        gris = randint(35, 80)

        draw.line(
            (x1, y1, x2, y2),
            fill=gris,
            width=1
        )

    return im


def _pixels_valides(masque_img, size):
    """Pixels bien à l'intérieur du sein, loin des bords (code commun aux lésions)."""

    masque_np = np.array(masque_img)
    valid_pixels = np.argwhere(masque_np > 120)

    marge = int(size * 0.15)

    return valid_pixels[
        (valid_pixels[:, 0] > marge) &
        (valid_pixels[:, 0] < size - marge) &
        (valid_pixels[:, 1] > marge) &
        (valid_pixels[:, 1] < size - marge)
    ]


def masse_irregulier(
    im,
    masque_img,
    lesion_masque,
    contraste_range=(55, 95),
    radius_range=(0.020, 0.055)
):

    size = im.size[0]

    valid_pixels = _pixels_valides(masque_img, size)

    if len(valid_pixels) == 0:
        return im, lesion_masque

    cy, cx = valid_pixels[randint(0, len(valid_pixels) - 1)]

    radius = randint(
        max(3, int(size * radius_range[0])),
        max(5, int(size * radius_range[1]))
    )

    contraste = randint(
        contraste_range[0],
        contraste_range[1]
    )

    temp = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(temp)

    points = []
    n_points = randint(9, 15)

    for k in range(n_points):

        angle = 2 * np.pi * k / n_points

        r = radius * np.random.uniform(0.65, 1.25)

        x = cx + int(r * np.cos(angle))
        y = cy + int(r * np.sin(angle))

        points.append((x, y))

    draw.polygon(points, fill=255)

    temp = temp.filter(
        ImageFilter.GaussianBlur(
            radius=np.random.uniform(size * 0.004, size * 0.010)
        )
    )

    temp_np = np.array(temp).astype(np.float32) / 255.0
    img_np = np.array(im).astype(np.float32)

    img_np += contraste * temp_np
    img_np = np.clip(img_np, 0, 255)

    lesion_np = np.array(lesion_masque).astype(np.uint8)
    lesion_np[temp_np > 0.25] = 255

    return Image.fromarray(img_np.astype(np.uint8)), Image.fromarray(lesion_np)


def microcalcifications(im, masque_img, lesion_masque, malignant=True):

    size = im.size[0]
    draw = ImageDraw.Draw(im)
    draw_masque = ImageDraw.Draw(lesion_masque)

    valid_pixels = _pixels_valides(masque_img, size)

    if len(valid_pixels) == 0:
        return im, lesion_masque

    cy, cx = valid_pixels[randint(0, len(valid_pixels) - 1)]

    if malignant:
        n_points = randint(6, 16)
        spread = randint(2, 7)
        intensity_range = (135, 210)
    else:
        n_points = randint(3, 8)
        spread = randint(4, 12)
        intensity_range = (95, 160)

    for _ in range(n_points):
        x = cx + randint(-spread, spread)
        y = cy + randint(-spread, spread)
        r = randint(1, 2)
        intensity = randint(*intensity_range)
        draw.ellipse((x-r, y-r, x+r, y+r), fill=intensity)
        draw_masque.ellipse((x-r, y-r, x+r, y+r), fill=255)

    return im, lesion_masque


def hard_negative(im, masque_img, contraste_range=(14, 28), radius_range=(0.018, 0.050)):

    faux_masque = Image.new("L", im.size, 0)

    im, _ = masse_irregulier(
        im,
        masque_img,
        faux_masque,
        contraste_range=contraste_range,
        radius_range=radius_range
    )

    arr = np.array(im).astype(np.float32)

    arr = np.clip(
        arr * np.random.uniform(0.96, 1.02),
        0,
        255
    )

    return Image.fromarray(arr.astype(np.uint8))


def stats_zones(img, breast_mask, lesion_mask=None):

    img_np = np.array(img).astype(np.float32)
    breast_np = np.array(breast_mask).astype(np.float32)

    # Zone du sein : pixels du masque assez blancs
    zone_sein = breast_np > 80

    print("===== Stats dans le sein =====")
    print("mean sein:", img_np[zone_sein].mean())
    print("std sein :", img_np[zone_sein].std())
    print("min sein :", img_np[zone_sein].min())
    print("max sein :", img_np[zone_sein].max())

    if lesion_mask is not None:

        lesion_np = np.array(lesion_mask)
        zone_lesion = lesion_np > 0

        if zone_lesion.sum() > 0:

            print("\n===== Stats lésion =====")
            print("mean lesion:", img_np[zone_lesion].mean())
            print("std lesion :", img_np[zone_lesion].std())
            print("min lesion :", img_np[zone_lesion].min())
            print("max lesion :", img_np[zone_lesion].max())
        else:
            print("\nPas de lésion dans ce masque.")


def _ajouter_lesion(im, bmasque, lesion_masque, lesion_type):

    if lesion_type == "mass":

        im, lesion_masque = masse_irregulier(
            im,
            bmasque,
            lesion_masque,
            contraste_range=(30, 50),
            radius_range=(0.020, 0.055)
        )

    elif lesion_type == "calcifications":

        im, lesion_masque = microcalcifications(
            im,
            bmasque,
            lesion_masque,
            malignant=True
        )

    elif lesion_type == "small_mass":

        im, lesion_masque = masse_irregulier(
            im,
            bmasque,
            lesion_masque,
            contraste_range=(22, 38),
            radius_range=(0.012, 0.030)
        )

        # Correction : le flou était appliqué à TOUTE l'image, donc "image floue" voulait dire
        # "small_mass" (raccourci : AUC de la netteté seule = 0.14). On floute seulement la
        # lésion et un petit voisinage, avec un bord progressif pour ne pas créer de contour.
        im = flou_local(im, lesion_masque, radius=np.random.uniform(0.3, 0.8))

    return im, lesion_masque


def flou_local(im, zone_masque, radius, marge=2):
    """Floute im seulement dans zone_masque (élargie de marge pixels), transition douce."""

    zone = Image.fromarray((np.array(zone_masque) > 0).astype(np.uint8) * 255)
    zone = zone.filter(ImageFilter.MaxFilter(2 * marge + 1)).filter(ImageFilter.GaussianBlur(marge))
    alpha = np.array(zone).astype(np.float32) / 255.0

    net = np.array(im).astype(np.float32)
    flou = np.array(im.filter(ImageFilter.GaussianBlur(radius=radius))).astype(np.float32)

    return Image.fromarray(np.clip(alpha * flou + (1 - alpha) * net, 0, 255).astype(np.uint8))


def generate_mammography(
    size=512,
    p_lesion=0.5,
    p_hard_negative=0.35,
    p_calcif_benignes=0.25,
    lesion_types=("mass", "calcifications", "small_mass"),
    return_breast_mask=False,
    infos=None
):
    """infos : dict optionnel, rempli avec ce qui a été tiré pour cette image (côté, type de
    lésion, faux nodule, calcifications bénignes), pour l'analyse d'erreurs par sous-groupe."""

    side = choice(["left", "right"])

    bmasque = masque(size=size, side=side)

    im = texture(
        bmasque,
        size=size,
        side=side
    )

    lesion_masque = Image.new("L", (size, size), 0)

    label = 0
    lesion_type = "none"
    faux_nodule = False
    calcif_benignes = False

    if random() < p_lesion:

        label = 1

        lesion_type = choice(list(lesion_types))

        # Correction : si aucun pixel valide n'est trouvé, masse_irregulier renvoie
        # l'image sans lésion -> on aurait label=1 avec un masque vide.
        # On réessaie quelques fois, puis on repasse en label=0 si ça échoue.
        for _ in range(5):
            im_lesion, lesion_masque = _ajouter_lesion(im, bmasque, lesion_masque, lesion_type)
            if np.array(lesion_masque).max() > 0:
                im = im_lesion
                break
        else:
            label = 0
            lesion_type = "none"

    else:

        if random() < p_hard_negative:
            faux_nodule = True
            im = hard_negative(im, bmasque)

        if random() < p_calcif_benignes:
            calcif_benignes = True
            im, _ = microcalcifications(
                im,
                bmasque,
                Image.new("L", (size, size), 0),
                malignant=False
            )

    im = bruit_gaussien(im, sigma=1)

    if random() < 0.25:
        im = im.filter(
            ImageFilter.GaussianBlur(radius=np.random.uniform(0.15, 0.45))
        )

    # Correction : on passe le côté pour que le marqueur reste hors du sein
    im = artefact(im, side=side)

    if infos is not None:
        infos.update(
            side=side,
            lesion_type=lesion_type,
            hard_negative=faux_nodule,
            benign_calcifications=calcif_benignes
        )

    if return_breast_mask:
        return im, label, lesion_masque, bmasque

    return im, label, lesion_masque


def mesurer_lesion(img, mask, largeur_anneau=3):
    """Surface (en pixels) et contraste visible d'une lésion : intensité moyenne dans le
    masque moins intensité moyenne dans un anneau autour. (0, 0.0) si le masque est vide."""

    img_np = np.asarray(img, dtype=np.float32)
    lesion = np.asarray(mask) > 0

    if not lesion.any():
        return 0, 0.0

    dilate = Image.fromarray(lesion.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(2 * largeur_anneau + 1)
    )
    anneau = (np.asarray(dilate) > 0) & ~lesion

    if not anneau.any():
        return int(lesion.sum()), 0.0

    return int(lesion.sum()), float(img_np[lesion].mean() - img_np[anneau].mean())


def assigner_split(df, val_size=0.2, seed=0):
    """Colonne split ("train" / "val") stratifiée sur le type de lésion
    (sur le label pour un ancien labels.csv sans métadonnées)."""

    split = pd.Series("train", index=df.index)

    if not val_size:
        return split

    strates = df["lesion_type"] if "lesion_type" in df.columns else df["label"]

    try:
        _, idx_val = train_test_split(df.index, test_size=val_size, random_state=seed, stratify=strates)
    except ValueError:
        # trop peu d'images par strate (petits datasets des tests) : tirage simple
        _, idx_val = train_test_split(df.index, test_size=val_size, random_state=seed)

    split.loc[idx_val] = "val"

    return split


def version_generateur():
    """Empreinte du code de ce fichier : elle change dès que le générateur est modifié."""

    # fins de ligne normalisées : même empreinte sous Windows et sous Linux (Colab)
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")

    return hashlib.sha256(code).hexdigest()[:12]


def parametres_generation(cfg):
    """Probabilités et types de lésions lus dans configs/generation.yaml."""

    return {
        "p_lesion": cfg["p_lesion"],
        "p_hard_negative": cfg["p_hard_negative"],
        "p_calcif_benignes": cfg["p_calcif_benignes"],
        "lesion_types": tuple(cfg["lesion_types"]),
    }


def generate_dataset(n, out_dir, img_size=128, seed=None, split="train_val", val_size=0.2,
                     **generation_kwargs):
    """Génère n images dans out_dir/images et out_dir/masks, puis écrit :

    - out_dir/labels.csv : chemins relatifs au dossier ("images/img_00000.png"), label,
      ce qui a été tiré pour chaque image (type de lésion, faux nodule, calcifications
      bénignes, côté), surface et contraste visible de la lésion, et la colonne split :
        split="train_val" -> "train" / "val", tirés une fois ici et relus par tous les scripts ;
        split="test"      -> toutes les images en "test" (jeu de test figé) ;
    - out_dir/meta.json : paramètres de génération et empreinte du générateur.
    """

    if seed is not None:
        set_seed(seed)

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    lignes = []

    for i in tqdm(range(n)):

        infos = {}
        im, label, lesion_masque = generate_mammography(
            size=img_size,
            infos=infos,
            **generation_kwargs
        )
        surface, contraste = mesurer_lesion(im, lesion_masque)

        image_path = f"images/img_{i:05d}.png"
        mask_path = f"masks/mask_{i:05d}.png"

        im.save(out_dir / image_path)
        lesion_masque.save(out_dir / mask_path)

        lignes.append({
            "image_path": image_path,
            "mask_path": mask_path,
            "label": label,
            **infos,
            "lesion_area": surface,
            "lesion_contrast": round(contraste, 2),
        })

    df = pd.DataFrame(lignes)

    if split == "test":
        df["split"] = "test"
    else:
        df["split"] = assigner_split(df, val_size, seed=seed or 0)

    df.to_csv(out_dir / "labels.csv", index=False)

    meta = {
        "n": n,
        "img_size": img_size,
        "seed": seed,
        "split": split,
        "val_size": None if split == "test" else val_size,
        "generation": {k: list(v) if isinstance(v, tuple) else v for k, v in generation_kwargs.items()},
        "generator_version": version_generateur(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return df
