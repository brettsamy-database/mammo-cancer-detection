import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from mammo.evaluation.metrics import dice_score, iou_score
from mammo.models import mlp_scratch as mlp
from mammo.models.cnn import CancerCNN
from mammo.models.segmentation import UNet
from mammo.training.loop import fit, mean_loss


def test_fit_garde_les_poids_de_la_meilleure_epoch():
    torch.manual_seed(0)
    X = torch.randn(64, 5)
    y = (X[:, 0] + 0.5 * torch.randn(64) > 0).float()
    train = DataLoader(TensorDataset(X[:48], y[:48]), batch_size=16, shuffle=True)
    val = DataLoader(TensorDataset(X[48:], y[48:]), batch_size=16)

    bce = torch.nn.BCEWithLogitsLoss()

    def criterion(logits, cible):
        return bce(logits.view(-1), cible)

    model = torch.nn.Linear(5, 1)
    history = fit(model, train, val, criterion, lambda m, loader, d: 0.0,
                  epochs=30, lr=0.5, patience=3, device="cpu")

    meilleure = min(history["val_loss"])
    assert len(history["val_loss"]) <= 30
    assert history["val_loss"][history["best_epoch"] - 1] == meilleure
    # le modèle rendu est celui de la meilleure epoch, pas celui de la dernière
    assert abs(mean_loss(model, val, criterion, "cpu") - meilleure) < 1e-6


def test_cnn_forward_128():
    model = CancerCNN(img_size=128)
    out = model(torch.zeros(4, 1, 128, 128))
    assert out.shape == (4, 1)


def test_cnn_autre_taille():
    model = CancerCNN(img_size=64)
    assert model(torch.zeros(2, 1, 64, 64)).shape == (2, 1)


def test_unet_forward():
    model = UNet(base=8, depth=3)
    out = model(torch.zeros(2, 1, 128, 128))
    assert out.shape == (2, 1, 128, 128)


def test_mlp_gradients_numeriques():
    """La backprop doit correspondre au gradient calculé par différences finies."""
    rng = np.random.default_rng(0)
    X = rng.random((5, 8))
    y = (rng.random((1, 8)) > 0.5).astype(float)

    np.random.seed(0)
    params = mlp.initialisation([5, 4, 1])

    acts = mlp.forward_propagation(X, params)
    grads = mlp.back_propagation(y, acts, params)

    eps = 1e-6
    W = params["W1"]
    i, j = 1, 2
    W[i, j] += eps
    loss_plus = mlp.log_loss(y, mlp.predict_proba(X, params))
    W[i, j] -= 2 * eps
    loss_moins = mlp.log_loss(y, mlp.predict_proba(X, params))
    W[i, j] += eps

    numerique = (loss_plus - loss_moins) / (2 * eps)
    assert abs(numerique - grads["dW1"][i, j]) < 1e-6


def test_mlp_entraine():
    rng = np.random.default_rng(0)
    X = rng.random((10, 50))
    y = (X[0:1] > 0.5).astype(float)

    params, hist = mlp.neural_network(X, y, hidden_layers=(8,), learning_rate=1.0, n_iter=200)
    assert hist["loss"][-1] < hist["loss"][0]
    assert mlp.predict(X, params).shape == (1, 50)


def test_dice_iou():
    a = np.zeros((4, 4)); a[:2] = 1
    b = np.zeros((4, 4)); b[:1] = 1
    assert abs(dice_score(a, a) - 1) < 1e-6
    assert abs(iou_score(a, b) - 0.5) < 1e-6
