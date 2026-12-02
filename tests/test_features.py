import numpy as np
from PIL import Image, ImageFilter

from mammo.data.features import features_globales, features_lesions
from mammo.data.synthetic import generate_mammography
from mammo.utils.seed import set_seed


def _image_saine():
    set_seed(0)
    im, _, _ = generate_mammography(size=128, p_lesion=0.0, p_hard_negative=0.0, p_calcif_benignes=0.0)
    return np.array(im)


def test_formes_et_valeurs_finies():
    X = np.stack([_image_saine()] * 3)

    g = features_globales(X)
    f = features_lesions(X)

    assert g.shape == (3, 4) and np.isfinite(g.to_numpy()).all()
    assert f.shape == (3, 4) and np.isfinite(f.to_numpy()).all()


def test_une_tache_claire_augmente_le_contraste():
    img = _image_saine()
    ys, xs = np.nonzero(img > 20)
    cy, cx = int(ys.mean()), int(xs.mean())  # centre du sein

    yy, xx = np.ogrid[:128, :128]
    avec_tache = img.astype(np.int16)
    avec_tache[(yy - cy) ** 2 + (xx - cx) ** 2 <= 16] += 80
    avec_tache = np.clip(avec_tache, 0, 255).astype(np.uint8)

    f = features_lesions(np.stack([img, avec_tache]))
    assert f["tache_contraste_max"][1] > f["tache_contraste_max"][0] + 20


def test_le_flou_baisse_la_nettete():
    img = _image_saine()
    floue = np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(0.8)))

    g = features_globales(np.stack([img, floue]))
    assert g["nettete"][1] < g["nettete"][0]
