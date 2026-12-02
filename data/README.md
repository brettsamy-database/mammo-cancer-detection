# Données

Ce dossier est ignoré par git (sauf ce README et les `.gitkeep`).

## `synthetic/` — mammographies synthétiques

À générer, ne se télécharge pas :

```bash
python scripts/generate_synthetic.py --config configs/generation.yaml
```

Contenu produit :

- `images/img_00000.png` … : mammographies en niveaux de gris (128×128 par défaut)
- `masks/mask_00000.png` … : masque de la lésion (blanc = lésion, noir partout si sain)
- `labels.csv` (chemins relatifs à ce dossier) :

  | colonne | contenu |
  |---|---|
  | `image_path`, `mask_path`, `label` | image, masque, 1 = cancer |
  | `side` | sein gauche / droit |
  | `lesion_type` | `mass`, `calcifications`, `small_mass`, ou `none` si sain |
  | `hard_negative` | image saine avec un faux nodule peu contrasté |
  | `benign_calcifications` | image saine avec des calcifications bénignes |
  | `lesion_area`, `lesion_contrast` | surface (pixels) et contraste visible de la lésion (moyenne dans le masque moins moyenne autour) |
  | `split` | `train` / `val`, tiré une fois à la génération (stratifié sur `lesion_type`) |

- `meta.json` : paramètres de génération, graine et empreinte du code du générateur

## `synthetic_test/` — jeu de test figé

Même format, toutes les lignes en `split = test`, généré avec une autre graine
(`test_seed`) la première fois que le script tourne, puis jamais régénéré automatiquement.
Il ne sert qu'à l'évaluation finale (`evaluate.py --split test`).

Un ancien dataset (`dataset2_mamo_synthetique.zip`, `dataset3_...`) peut aussi être
dézippé dans `synthetic/` : les anciens préfixes de chemins dans `labels.csv` sont gérés
automatiquement par `mammo.utils.paths.resolve_data_path`, et sans colonne `split` un
train / val est tiré à la volée (graine 0).

## `raw/cbis-ddsm/` — vraies mammographies

CBIS-DDSM (Curated Breast Imaging Subset of DDSM) :

- source officielle : The Cancer Imaging Archive (TCIA), collection « CBIS-DDSM » (DICOM, ~160 Go)
- version JPEG plus légère disponible sur Kaggle (rechercher « CBIS-DDSM breast cancer image dataset »)

Mettre les fichiers bruts dans `raw/cbis-ddsm/` sans les modifier.

## `processed/`

Images redimensionnées / converties en PNG et splits train/test.
Objectif : produire ici un `labels.csv` au même format que le synthétique,
pour réutiliser `mammo.data.datasets.load_images` sans changement.
