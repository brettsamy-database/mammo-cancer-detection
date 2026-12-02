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
- `labels.csv` : colonnes `image_path, mask_path, label` (chemins relatifs à ce dossier)

Un ancien dataset (`dataset2_mamo_synthetique.zip`, `dataset3_...`) peut aussi être
dézippé ici : les anciens préfixes de chemins dans `labels.csv` sont gérés
automatiquement par `mammo.utils.paths.resolve_data_path`.

## `raw/cbis-ddsm/` — vraies mammographies

CBIS-DDSM (Curated Breast Imaging Subset of DDSM) :

- source officielle : The Cancer Imaging Archive (TCIA), collection « CBIS-DDSM » (DICOM, ~160 Go)
- version JPEG plus légère disponible sur Kaggle (rechercher « CBIS-DDSM breast cancer image dataset »)

Mettre les fichiers bruts dans `raw/cbis-ddsm/` sans les modifier.

## `processed/`

Images redimensionnées / converties en PNG et splits train/test.
Objectif : produire ici un `labels.csv` au même format que le synthétique,
pour réutiliser `mammo.data.datasets.load_images` sans changement.
