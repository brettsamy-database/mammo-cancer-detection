"""Pipeline complet U-Net + classifieur de patch, et comparaison avec le classifieur d'images
entières, à conditions égales (mêmes images, score par image).

Pour une mammographie :
1. le U-Net (image 512) donne une carte de probabilité de lésion ;
2. zones candidates = composantes connexes au-dessus du seuil, les top_k plus probables
   (au moins une : sans composante, une petite zone autour du pixel le plus probable) ;
3. chaque zone est ramenée aux coordonnées du JPEG d'origine (boites.csv) et découpée à
   pleine résolution exactement comme les patchs d'entraînement (decouper_patch) ;
4. le classifieur de patch donne une probabilité de malignité par zone ;
   score de l'image = la plus suspecte de ses zones.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

from mammo.data.patches import carre_autour, decouper_patch, vers_origine

Image.MAX_IMAGE_PIXELS = None


@torch.no_grad()
def probas_patchs(model, patchs, device, batch_size=32):
    """Probabilité de malignité de patchs uint8 (N, H, W)."""

    model.eval()
    out = []
    for i in range(0, len(patchs), batch_size):
        x = torch.tensor(np.asarray(patchs[i:i + batch_size]), dtype=torch.float32).unsqueeze(1) / 255.0
        out.append(torch.sigmoid(model(x.to(device))).view(-1).cpu().numpy())

    return np.concatenate(out) if out else np.zeros(0)


@torch.no_grad()
def carte_unet(unet, img512, device):
    """Carte de probabilité de lésion (H, W) pour une image uint8."""

    unet.eval()
    x = torch.tensor(img512, dtype=torch.float32)[None, None] / 255.0
    return torch.sigmoid(unet(x.to(device)))[0, 0].cpu().numpy()


def zones_candidates(carte, seuil=0.5, top_k=3, cote_defaut=16):
    """[(score, (haut, bas, gauche, droite))] : composantes au-dessus du seuil, triées par
    probabilité maximale ; au moins une zone (autour du pixel le plus probable)."""

    etiquettes, n = ndi.label(carte >= seuil)
    zones = []
    for i, sl in enumerate(ndi.find_objects(etiquettes), start=1):
        score = float(carte[sl][etiquettes[sl] == i].max())
        zones.append((score, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)))

    if not zones:
        y, x = np.unravel_index(np.argmax(carte), carte.shape)
        d = cote_defaut // 2
        zones = [(float(carte[y, x]), (max(0, y - d), y + d, max(0, x - d), x + d))]

    return sorted(zones, key=lambda z: -z[0])[:top_k]


def lesions_touchees(mask512, zones):
    """(nombre de lésions du vrai masque, nombre touchées par au moins une zone candidate)."""

    etiquettes, n = ndi.label(mask512 > 0)
    touchees = 0
    for i in range(1, n + 1):
        lesion = etiquettes == i
        if any(lesion[h:b, g:d].any() for _, (h, b, g, d) in zones):
            touchees += 1

    return n, touchees


def pipeline_images(df_images, boites, unet, classifieur, device, seuil=0.5, top_k=3,
                    taille_patch=256, cote_min=256, marge=1.25):
    """Score du pipeline pour chaque image de df_images (chemins absolus, colonnes de labels.csv
    des images 512) + statistiques de détection des lésions par le U-Net."""

    lignes = []
    for _, row in df_images.iterrows():
        nom = Path(row["image_path"]).stem
        img512 = np.array(Image.open(row["image_path"]).convert("L"))
        mask512 = np.array(Image.open(row["mask_path"]).convert("L"))

        zones = zones_candidates(carte_unet(unet, img512, device), seuil, top_k)
        n_lesions, n_touchees = lesions_touchees(mask512, zones)

        recadrage = boites.loc[nom]
        source = np.array(Image.open(recadrage["source"]).convert("L"))
        patchs = []
        for _, boite in zones:
            haut, gauche, cote = carre_autour(vers_origine(boite, recadrage, img512.shape[0]), cote_min, marge)
            patchs.append(decouper_patch(source, haut, gauche, cote, taille_patch))

        p = probas_patchs(classifieur, patchs, device)
        lignes.append({"nom": nom, "score_pipeline": float(p.max()), "n_zones": len(zones),
                       "n_lesions": n_lesions, "n_lesions_touchees": n_touchees})

    return pd.DataFrame(lignes)


@torch.no_grad()
def analyser_mammographie(img, unet, classif_image, classif_patch, device, seuil=0.5, top_k=3,
                          taille=512, taille_patch=256, cote_min=256, marge=1.25):
    """Une mammographie brute (JPEG d'origine, uint8 (H, W)) -> tout ce que voit la méthode
    retenue, avec EXACTEMENT les prétraitements de l'entraînement (demo/app.py) :
    image 512, carte du U-Net, zones avec leur probabilité de malignité, score image entière,
    score du pipeline et score final (moyenne des deux, ligne 4 de compare_cbis.py)."""

    from mammo.data.cbis import au_carre, boite_sein, masquer_hors_sein
    from mammo.data.patches import recadrage_512

    masque = masquer_hors_sein(img)
    haut, bas, gauche, droite = boite_sein(masque)
    img512 = np.array(Image.fromarray(au_carre(masque[haut:bas, gauche:droite]))
                      .resize((taille, taille), Image.LANCZOS))
    recadrage = recadrage_512(img)

    carte = carte_unet(unet, img512, device)
    zones = zones_candidates(carte, seuil, top_k)
    patchs = []
    for _, boite in zones:
        h, g, c = carre_autour(vers_origine(boite, recadrage, taille), cote_min, marge)
        patchs.append(decouper_patch(img, h, g, c, taille_patch))
    p_zones = probas_patchs(classif_patch, patchs, device)

    classif_image.eval()
    x = torch.tensor(img512, dtype=torch.float32)[None, None] / 255.0
    score_image = float(torch.sigmoid(classif_image(x.to(device))).item())
    score_pipeline = float(p_zones.max())

    return {"img512": img512, "carte": carte, "patchs": patchs,
            "zones": [(boite, float(s_unet), float(p)) for (s_unet, boite), p in zip(zones, p_zones)],
            "score_image": score_image, "score_pipeline": score_pipeline,
            "score_final": (score_image + score_pipeline) / 2}


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def tableau_comparaison(df, colonnes_scores):
    """AUC par image, par sein (moyenne des vues CC / MLO) et par type de lésion, pour chaque
    colonne de score de df (une ligne par image : label, patient_id, side, lesion_type)."""

    sein = df["patient_id"].astype(str) + "_" + df["side"].astype(str)
    lignes = []
    for nom, col in colonnes_scores.items():
        par_sein = df.assign(sein=sein).groupby("sein").agg(label=("label", "max"), s=(col, "mean"))
        ligne = {"méthode": nom, "AUC image": auc(df["label"], df[col]),
                 "AUC sein": auc(par_sein["label"], par_sein["s"])}
        for t in ("calcifications", "mass"):
            g = df[df["lesion_type"] == t]
            ligne[f"AUC {t}"] = auc(g["label"], g[col])
        lignes.append(ligne)

    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- patchs façon U-Net

def _intersecte(a, b):
    """Deux boîtes (haut, bas, gauche, droite) se chevauchent-elles ?"""
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def preparer_patchs_unet(images, lesions, boites, unet, device, out_dir, seuil=0.5, top_k=3,
                         taille=256, cote_min=256, marge=1.25, n_decales=2, decalage=0.15,
                         zoom=(0.8, 1.25), seed=0):
    """Patchs découpés autour des zones proposées par le U-Net, EXACTEMENT comme le pipeline
    (pipeline_images), pour entraîner le classifieur dans les conditions où il sera utilisé.

    images  : lignes de labels.csv des images 512 (chemins absolus), colonne split
    lesions : labels.csv des vrais patchs (position les_* de chaque lésion dans le JPEG d'origine)
    Étiquette d'une zone : 1 si elle touche une lésion MALIGNE, 0 sinon (lésion bénigne ou
    fausse zone : le classifieur apprend aussi à écarter les fausses zones du U-Net).
    En train, n_decales copies en plus avec un centre décalé (± decalage x côté) et un côté
    multiplié par zoom : le U-Net, entraîné sur ces images, y trouve des zones plus propres que
    sur des images nouvelles ; le décalage imite ses erreurs de cadrage.
    """

    out_dir = Path(out_dir)
    (out_dir / "patches").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    par_image = {nom: g for nom, g in lesions.groupby("image_source")}
    lignes = []

    for _, row in images.iterrows():
        nom = Path(row["image_path"]).stem
        if nom not in par_image or nom not in boites.index:
            continue
        les = par_image[nom]
        boites_les = [((l.les_haut, l.les_bas, l.les_gauche, l.les_droite), l.label == 1) for l in les.itertuples()]

        img512 = np.array(Image.open(row["image_path"]).convert("L"))
        zones = zones_candidates(carte_unet(unet, img512, device), seuil, top_k)
        source = np.array(Image.open(boites.loc[nom, "source"]).convert("L"))
        masque = np.zeros(source.shape, dtype=np.uint8)
        for (h, b, g, d), _ in boites_les:
            masque[h:b, g:d] = 255

        for i, (score, boite) in enumerate(zones):
            bo = vers_origine(boite, boites.loc[nom], img512.shape[0])
            touche = [maligne for b, maligne in boites_les if _intersecte(bo, b)]
            haut, gauche, cote = carre_autour(bo, cote_min, marge)

            copies = [(haut, gauche, cote)]
            for _ in range(n_decales if row["split"] == "train" else 0):
                c = int(cote * rng.uniform(*zoom))
                cy = haut + cote // 2 + int(rng.uniform(-decalage, decalage) * cote)
                cx = gauche + cote // 2 + int(rng.uniform(-decalage, decalage) * cote)
                copies.append((cy - c // 2, cx - c // 2, c))

            for k, (h, g, c) in enumerate(copies):
                fichier = f"{nom}_z{i}_{k}.png"
                Image.fromarray(decouper_patch(source, h, g, c, taille)).save(out_dir / "patches" / fichier)
                Image.fromarray(decouper_patch(masque, h, g, c, taille, Image.NEAREST)).save(out_dir / "masks" / fichier)
                lignes.append({
                    "image_path": f"patches/{fichier}", "mask_path": f"masks/{fichier}",
                    "label": int(any(touche)), "image_source": nom, "origine": "unet",
                    "zone_touche_lesion": bool(touche), "score_unet": round(score, 4), "decale": k > 0,
                    "patient_id": row["patient_id"], "side": row["side"], "view": row["view"],
                    "lesion_type": row["lesion_type"], "pathology": row["pathology"],
                    "subtlety": row["subtlety"], "split": row["split"],
                })

    return pd.DataFrame(lignes)
