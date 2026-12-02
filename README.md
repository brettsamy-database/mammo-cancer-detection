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
# 1. Générer le dataset synthétique -> data/synthetic/
python scripts/generate_synthetic.py --config configs/generation.yaml

# 2. Entraîner
python scripts/train.py --config configs/cnn_classif.yaml
python scripts/train.py --config configs/unet_segmentation.yaml

# 3. Évaluer (même split train/test que l'entraînement)
python scripts/evaluate.py --config configs/cnn_classif.yaml

# Tests
pytest
```

Les hyperparamètres se changent dans `configs/*.yaml`, pas dans le code.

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
