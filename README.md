# mammo-cancer-detection

Détection de cancer du sein sur mammographies.

1. **Données synthétiques** : on génère des mammographies réalistes avec masses,
   microcalcifications, faux positifs difficiles (hard negatives) et leur masque de lésion.
2. **Tâche 1 — classification** (cancer / sain) : baselines scikit-learn, réseau
   de neurones codé from scratch en numpy, puis CNN PyTorch.
3. **Tâche 2 — localisation** : U-Net qui prédit le masque de la lésion (Dice / IoU).
4. **Ensuite** : passage aux vraies mammographies CBIS-DDSM.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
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

## Organisation

| Dossier | Rôle |
|---|---|
| `src/mammo/` | tout le code réutilisable (données, modèles, entraînement, métriques) |
| `notebooks/` | exploration uniquement, ils importent depuis `src/` |
| `scripts/` | points d'entrée en ligne de commande |
| `configs/` | un YAML par expérience |
| `data/` | données (ignorées par git), voir `data/README.md` |
| `checkpoints/` | poids des modèles `.pt` (ignorés par git) |
| `results/` | figures et métriques |
| `tests/` | `pytest` |
