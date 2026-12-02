"""Caractéristiques calculées à la main sur les images, sans utiliser le masque.

- features_globales : statistiques de l'image entière (netteté, luminosité...). Elles ne
  devraient pas prédire le cancer ; si elles le font, un modèle peut tricher sans regarder
  la lésion (raccourci dans les données).
- features_lesions : indices simples de lésion (tache plus claire que le tissu autour,
  amas de points brillants), pour mesurer la difficulté du dataset avec des modèles lisibles.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def zone_sein(img, seuil=20, marge=2):
    """Pixels du sein (le fond est noir), érodés de quelques pixels pour éviter le bord."""

    zone = ndi.binary_erosion(img > seuil, iterations=marge)

    return zone if zone.any() else np.ones_like(zone)


def nettete(img, zone):
    """Variance du laplacien dans le sein : elle baisse quand l'image est floue."""

    return float(ndi.laplace(img.astype(np.float32))[zone].var())


def features_globales(X_images):

    lignes = []

    for img in X_images:
        zone = zone_sein(img)
        tissu = img[zone].astype(np.float32)
        lignes.append({
            "nettete": nettete(img, zone),
            "moyenne": float(tissu.mean()),
            "ecart_type": float(tissu.std()),
            "surface_sein": float(zone.mean()),
        })

    return pd.DataFrame(lignes)


def _moyenne_locale(img, zone, sigma):
    """Moyenne locale du tissu seul : le fond noir n'est pas compté, donc pas d'effet de bord."""

    somme = ndi.gaussian_filter(img * zone, sigma)
    poids = ndi.gaussian_filter(zone.astype(np.float32), sigma)

    return somme / np.maximum(poids, 1e-3)


def features_lesions(X_images, seuil_points=40, fenetre=11):
    """Quatre indices par image :

    - tache_contraste_max / tache_contraste_p99 : tache plus claire que le tissu autour, à
      l'échelle d'une masse (image lissée moins moyenne locale large) ;
    - points_intensite_max : point brillant le plus contrasté (échelle d'une microcalcification) ;
    - points_densite_max : nombre maximal de pixels de points brillants dans une fenêtre
      fenetre x fenetre. Des points serrés font un amas suspect (même idée de densité que DBSCAN).
    """

    lignes = []

    for img in X_images:
        a = img.astype(np.float32)
        zone = zone_sein(img)

        tache = (ndi.gaussian_filter(a, 1.5) - _moyenne_locale(a, zone, 6))[zone]
        points = a - _moyenne_locale(a, zone, 2)
        brillants = (points > seuil_points) & zone
        densite = ndi.uniform_filter(brillants.astype(np.float32), fenetre) * fenetre ** 2

        lignes.append({
            "tache_contraste_max": float(tache.max()),
            "tache_contraste_p99": float(np.percentile(tache, 99)),
            "points_intensite_max": float(points[zone].max()),
            "points_densite_max": float(densite.max()),
        })

    return pd.DataFrame(lignes)
