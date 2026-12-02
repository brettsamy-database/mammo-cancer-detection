"""Analyse d'erreurs par sous-groupe, grâce aux métadonnées écrites par le générateur."""

import numpy as np
import pandas as pd


def erreurs_par_groupe(df, y_true, y_pred):
    """Rappel par type de lésion et par quartile de contraste visible (images avec cancer),
    taux de faux positifs par sous-groupe d'images saines (faux nodule, calcifications bénignes)."""

    d = df.assign(y_true=np.asarray(y_true), y_pred=np.asarray(y_pred))
    malades, saines = d[d["y_true"] == 1], d[d["y_true"] == 0]
    lignes = []

    def ajouter(groupe, g, metrique):
        if len(g):
            lignes.append({"groupe": groupe, "n": len(g), "metrique": metrique,
                           "valeur": round(float(g["y_pred"].mean()), 3)})

    ajouter("toutes les images avec cancer", malades, "rappel")

    if "lesion_type" not in d.columns:  # ancien labels.csv sans métadonnées
        ajouter("toutes les images saines", saines, "taux de faux positifs")
        return pd.DataFrame(lignes)

    for type_lesion, g in malades.groupby("lesion_type"):
        ajouter(f"lésion : {type_lesion}", g, "rappel")

    quartiles = pd.qcut(malades["lesion_contrast"], 4, duplicates="drop")
    for intervalle, g in malades.groupby(quartiles, observed=True):
        ajouter(f"contraste visible {g['lesion_contrast'].min():.0f} à {g['lesion_contrast'].max():.0f}",
                g, "rappel")

    faux_nodule = saines["hard_negative"].astype(bool)
    calcif = saines["benign_calcifications"].astype(bool)

    ajouter("saine : faux nodule", saines[faux_nodule], "taux de faux positifs")
    ajouter("saine : calcifications bénignes", saines[calcif], "taux de faux positifs")
    ajouter("saine : rien de trompeur", saines[~faux_nodule & ~calcif], "taux de faux positifs")
    ajouter("toutes les images saines", saines, "taux de faux positifs")

    return pd.DataFrame(lignes)
