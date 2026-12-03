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

CBIS-DDSM (Curated Breast Imaging Subset of DDSM). À télécharger soi-même (compte requis) :

- **version utilisée** : JPEG sur Kaggle, « CBIS-DDSM Breast Cancer Image Dataset »
  (`awsaf49/cbis-ddsm-breast-cancer-image-dataset`, ~ 6 Go). Avec un token API Kaggle
  (`%USERPROFILE%\.kaggle\kaggle.json`) :

  ```bash
  kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p data/raw/cbis-ddsm --unzip
  ```

- **autre version Kaggle acceptée (format « jpg_img »)** : un dossier contenant
  `mass_case(with_jpg_img).csv`, `calc_case(with_jpg_img).csv` et `jpg_img/`. Détectée
  automatiquement, elle peut rester où elle est :

  ```bash
  python scripts/prepare_cbis_ddsm.py --raw "C:/Users/Shadow/Downloads/k_CBIS-DDSM"
  ```

  Dans cette version, les colonnes `jpg_crop_img_path` / `jpg_ROI_img_path` pointent vers des
  dossiers inexistants (mauvais UID de série) et les noms de fichiers ne disent pas lequel est
  le masque : le script retrouve le dossier par le préfixe `<sujet>-<UID d'étude>` et prend
  comme masque le plus grand JPEG (taille de la mammographie). Les masques en niveaux de gris
  sont rejetés (compteur `masques_rejetes` dans `meta.json`).

- source officielle : The Cancer Imaging Archive (TCIA), DICOM, ~ 160 Go (non gérée ici).

Dézipper dans `raw/cbis-ddsm/` sans rien modifier : on doit y trouver `csv/` (les 4
`*_case_description_*_set.csv` et `dicom_info.csv`) et `jpeg/<UID de série>/*.jpg`.

## `processed/cbis-ddsm/` — CBIS-DDSM au format du projet

```bash
python scripts/prepare_cbis_ddsm.py              # 512 x 512 ; --limit 20 pour un essai
```

- `images/`, `masks/` : sein recadré (fond noir et étiquettes retirés), complété en carré,
  redimensionné. Masque = union des ROI de toutes les anomalies de l'image.
- `labels.csv` : une ligne par mammographie (une anomalie par ligne dans les CSV d'origine,
  et une même vue peut être dans le CSV « mass » et dans le CSV « calc » : on fusionne).

  | colonne | contenu |
  |---|---|
  | `image_path`, `mask_path`, `label` | 1 = au moins une anomalie MALIGNANT, 0 = toutes bénignes |
  | `side`, `view`, `patient_id` | sein gauche / droit, vue CC / MLO, patiente |
  | `lesion_type` | `mass`, `calcifications` ou `calcifications+mass` |
  | `pathology`, `n_abnormalities` | pathologies présentes, nombre d'anomalies |
  | `subtlety`, `assessment`, `breast_density` | subtilité 1–5, BI-RADS, densité 1–4 |
  | `lesion_area` | surface du masque après redimensionnement (pixels) |
  | `split` | `test` = test officiel CBIS-DDSM ; `train` / `val` tirés dans le train officiel, groupés par patiente |

**Différence majeure avec le synthétique** : CBIS-DDSM ne contient pas d'images saines.
Chaque image a au moins une lésion ; la tâche devient « maligne ou bénigne ».
Les patientes présentes à la fois dans le train et le test officiels sont retirées du train.
