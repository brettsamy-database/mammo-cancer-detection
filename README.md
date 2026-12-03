# mammo-cancer-detection

[![tests](https://github.com/brettsamy-database/mammo-cancer-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/brettsamy-database/mammo-cancer-detection/actions/workflows/tests.yml)

## In short (English)

Classifying breast lesions as **malignant vs benign** on real mammograms (CBIS-DDSM, 2,997
images, patient-grouped train/val split, official test set of 641 images used **once**).

| Method | Val AUC | **Test AUC** | Test AUC per breast |
|---|---|---|---|
| Whole image (ResNet18, 512 px, progressive unfreezing) | 0.771 | 0.670 [95% CI 0.62–0.71] | 0.707 |
| Patch at the true lesion location (upper bound) | 0.782 | 0.745 | 0.773 |
| U-Net proposes regions → full-resolution patch classifier | 0.758 | 0.643 | 0.671 |
| **Whole image + U-Net pipeline (average, chosen before test)** | **0.806** | **0.702** | **0.738** |

<p align="center">
  <img src="results/figures/roc_test.png" width="42%" alt="ROC curves on the test set">
  <img src="results/figures/exemple_demo.png" width="54%" alt="Demo output: U-Net region and full-resolution patch">
</p>

What the project shows:
- **Baselines first**: synthetic data, scikit-learn, an MLP written in numpy, a CNN from
  scratch (0.63), then transfer learning (0.73 → 0.77 with strong augmentation and
  plateau-triggered unfreezing).
- **Error analysis drives the next step**: the whole-image model misses calcifications and
  small lesions (lost at 512 px), so a U-Net localises candidate regions and a classifier
  judges them at full resolution.
- **Debugging a train/inference mismatch**: the first pipeline scored only 0.654 because the
  patch classifier had been trained on perfectly centred lesions. Retraining it on the
  regions the U-Net actually proposes (false alarms included) brought it to 0.758.
- **Honest evaluation**: thresholds chosen on validation, bootstrap confidence intervals,
  per-breast AUC, MC-dropout uncertainty, test set touched once. All methods lose 0.04–0.10
  AUC from validation to test (the official CBIS-DDSM test split is harder, and validation
  was used for many decisions); the ranking holds.
- **Engineering**: `src/` package, one YAML per experiment, 37 `pytest` tests run by GitHub
  Actions, a [Gradio demo](demo/app.py) that reuses the exact evaluated pipeline.

Limits: modest absolute scores (512 px input, single training seed, small dataset); not a
medical device. The rest of this README is in French.

---

Détection de cancer du sein sur mammographies.

1. **Données synthétiques** : on génère des mammographies réalistes avec masses,
   microcalcifications, faux positifs difficiles (hard negatives) et leur masque de lésion.
2. **Tâche 1 — classification** (cancer / sain) : baselines scikit-learn, réseau
   de neurones codé from scratch en numpy, puis CNN PyTorch.
3. **Tâche 2 — localisation** : U-Net qui prédit le masque de la lésion (Dice / IoU).
4. **Vraies mammographies CBIS-DDSM** : voir « Résultats sur CBIS-DDSM : la démarche ».

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
# GPU NVIDIA sous Windows : torch avec CUDA AVANT le reste (pip install torch seul = CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .                # rend `import mammo` disponible partout (notebooks, scripts)
```

Sur Google Colab :

```python
!git clone <url-du-repo> && %cd mammo-cancer-detection && pip install -e .
```

## Lancer

```bash
# 1. Générer les données : data/synthetic/ (train + val) et, une seule fois,
#    le jeu de test figé data/synthetic_test/ (autre graine)
python scripts/generate_synthetic.py --config configs/generation.yaml

# 2. Contrôler le dataset : raccourcis possibles et difficulté pour des règles simples
python scripts/audit_dataset.py

# 3. Entraîner : early stopping sur la validation, meilleur modèle sauvegardé avec sa config et son seuil
python scripts/train.py --config configs/cnn_classif.yaml
python scripts/train.py --config configs/unet_segmentation.yaml

# 4. Évaluer sur la validation : AUC, sensibilité / spécificité avec IC à 95 %, analyse d'erreurs
python scripts/evaluate.py --config configs/cnn_classif.yaml

# 5. Une seule fois, quand le modèle est choisi : le jeu de test figé
python scripts/evaluate.py --config configs/cnn_classif.yaml --split test

# 6. Vraies mammographies : télécharger CBIS-DDSM (voir data/README.md), puis
python scripts/prepare_cbis_ddsm.py
python scripts/train.py --config configs/cnn_cbis.yaml
python scripts/evaluate.py --config configs/cnn_cbis.yaml
python scripts/train.py --config configs/unet_cbis.yaml

# Tests
pytest
```

Les hyperparamètres se changent dans `configs/*.yaml`, pas dans le code.

## Protocole d'évaluation

| Partie | Sert à |
|---|---|
| train | apprendre les poids |
| val | early stopping, choix du seuil de décision, comparaison des modèles |
| test (figé) | estimer la performance finale, une seule fois, sans rien régler dessus |

- Le split train / val est tiré une fois à la génération (colonne `split` de `labels.csv`) :
  tous les scripts et notebooks utilisent les mêmes images.
- Le seuil de décision est celui qui atteint `target_recall` sur la validation ; il est
  enregistré dans le checkpoint et réutilisé tel quel sur le test.
- `meta.json` garde les paramètres et l'empreinte du générateur. Si `synthetic.py` change,
  les scripts préviennent que le jeu de test figé ne vient plus du même générateur
  (le régénérer avec `--regenerate-test`).

## Résultats sur CBIS-DDSM : la démarche

Tâche : dire si une mammographie contient une lésion **maligne ou bénigne** (CBIS-DDSM n'a pas
d'images saines). Critère principal : l'AUC. Données : 2 997 mammographies, split train / val
groupé par patiente, test = **test officiel** de CBIS-DDSM (641 images, regardé une seule fois).

**1. Classer l'image entière.** Un CNN entraîné de zéro plafonne à 0,63 d'AUC (val). Un ResNet18
pré-entraîné sur ImageNet monte à 0,73 mais sur-apprend ; avec une augmentation forte et un
dégel progressif des couches (on dégèle un bloc quand l'AUC stagne), il atteint 0,771.
L'analyse d'erreurs montre qu'il rate surtout les calcifications et les petites lésions,
perdues quand on réduit l'image à 512 px.

**2. Regarder la lésion à pleine résolution.** Un classifieur de patch (256 px découpés autour
de la lésion) fait mieux (0,782 par image en val), mais il a besoin de savoir où est la lésion :
c'est un plafond, pas un système utilisable seul.

**3. Trouver la lésion avec un U-Net.** Un U-Net (encodeur ResNet34) propose jusqu'à 3 zones par
image ; il touche 70 % des lésions. Premier pipeline U-Net + patch : seulement 0,654. Diagnostic :
le classifieur avait appris sur des patchs parfaitement centrés et voyait en usage des zones
décentrées et des fausses alarmes.

**4. Corriger ce décalage.** On ré-entraîne le classifieur sur les zones que propose le U-Net
lui-même (étiquette 1 si la zone touche une lésion maligne, 0 sinon, fausses zones comprises).
Le pipeline passe de 0,654 à 0,758 en validation. Combiné au modèle image entière (moyenne des
deux scores), il donne le meilleur résultat : **0,806 par image, 0,830 par sein** (val).

**5. Test final (une seule fois, méthodes choisies avant) :**

| Méthode | AUC val | AUC test | AUC test par sein |
|---|---|---|---|
| Image entière (ResNet18 v2) | 0,771 | 0,670 [IC 95 % 0,62–0,71] | 0,707 |
| Patch, emplacement réel (plafond) | 0,782 | 0,745 | 0,773 |
| Pipeline U-Net + patch | 0,758 | 0,643 | 0,671 |
| **Image entière + pipeline (retenu)** | **0,806** | **0,702** | **0,738** |

**Ce que le test apprend.**
- Tous les modèles perdent 0,04 à 0,10 d'AUC entre la validation et le test. Deux raisons :
  le test officiel de CBIS-DDSM est connu pour être plus difficile que le train (autre
  répartition des cas), et la validation a servi à beaucoup de choix (époques, seuils,
  méthodes), ce qui la rend un peu optimiste.
- Le plus touché est le modèle image entière sur les **calcifications** (0,748 → 0,566) :
  à 512 px, il ne voit pas assez les petites calcifications. Le classifieur de patch à
  pleine résolution résiste beaucoup mieux (0,742).
- Le classement est conservé : combiner l'image entière et le pipeline reste mieux que
  chacun seul (0,702 contre 0,670 et 0,643).
- L'écart restant avec le plafond (0,745) vient du U-Net, qui ne touche que 67 % des lésions
  du test, et 56 % des calcifications.

Pistes : mesurer la variance entre graines d'entraînement (outil prêt, non lancé :
`train.py --seed N` puis `scripts/graines_cbis.py`), U-Net plus précis sur les
calcifications, entraînement sans copies décalées (le classifieur de patch sur-apprend vite),
ensembles de modèles, jeux de données plus grands (VinDr, CMMD, RSNA).

**Démo** ([demo/app.py](demo/app.py)) : on charge le JPEG d'origine d'une mammographie, on
voit la carte du U-Net, les zones découpées à pleine résolution avec leur score, et le score
final. Elle appelle `analyser_mammographie` (`src/mammo/evaluation/pipeline.py`), le même code
que l'évaluation (vérifié : mêmes scores à 1e-3 près). Outil d'étude, pas un dispositif médical.

```bash
pip install -r demo/requirements.txt
python demo/app.py          # http://127.0.0.1:7860 (checkpoints entraînés nécessaires)
```

```bash
python scripts/prepare_cbis_ddsm.py --raw <dossier CBIS>
python scripts/prepare_patches.py --raw <dossier CBIS>
python scripts/train.py --config configs/cnn_cbis_resnet18_v2.yaml
python scripts/train.py --config configs/patch_cbis_resnet18.yaml
python scripts/train.py --config configs/unet_cbis_resnet34.yaml
python scripts/prepare_patches_unet.py
python scripts/train.py --config configs/patch_cbis_resnet18_unet.yaml
python scripts/compare_cbis.py --patch-config configs/patch_cbis_resnet18_unet.yaml [--split test]
python scripts/figures_readme.py
```

## Organisation

| Dossier | Rôle |
|---|---|
| `src/mammo/` | tout le code réutilisable (données, modèles, entraînement, métriques) |
| `notebooks/` | exploration uniquement, ils importent depuis `src/` |
| `scripts/` | points d'entrée en ligne de commande |
| `demo/` | démo Gradio de la méthode retenue |
| `.github/workflows/` | intégration continue : `pytest` à chaque push |
| `configs/` | un YAML par expérience |
| `data/` | données (ignorées par git), voir `data/README.md` |
| `checkpoints/` | poids des modèles `.pt` (ignorés par git) |
| `results/` | figures et métriques |
| `tests/` | `pytest` |
