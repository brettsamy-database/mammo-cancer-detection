import numpy as np
import torch

from mammo.evaluation.metrics import dice_score, iou_score
from mammo.models import mlp_scratch as mlp
from mammo.models.cnn import CancerCNN
from mammo.models.segmentation import UNet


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
