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


def test_pretrained_classifier_niveaux_de_gris():
    import torch
    from mammo.models.pretrained import PretrainedClassifier

    model = PretrainedClassifier("resnet18", pretrained=False)
    out = model(torch.rand(2, 1, 64, 64))
    assert out.shape == (2, 1)


def test_fit_monitor_metric_garde_la_meilleure_metrique():
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from mammo.training.loop import fit

    torch.manual_seed(0)
    X, y = torch.rand(16, 1, 8, 8), torch.rand(16, 1)
    loader = DataLoader(TensorDataset(X, y), batch_size=8)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64, 1))
    valeurs = iter([0.5, 0.9, 0.6, 0.7, 0.8])  # meilleure métrique à l'epoch 2

    history = fit(model, loader, loader, torch.nn.MSELoss(), lambda m, l, d: next(valeurs),
                  epochs=5, lr=0.01, patience=3, device=torch.device("cpu"), monitor="metric")

    assert history["best_epoch"] == 2
    assert len(history["val_metric"]) == 5  # patience 3 : arrêt après l'epoch 5


def test_degel_progressif_resnet():
    import torch
    from mammo.models.pretrained import PretrainedClassifier

    model = PretrainedClassifier("resnet18", pretrained=False)
    model.train()
    model.degeler(1)  # tête seule
    assert all(p.requires_grad for p in model.net.fc.parameters())
    assert not any(p.requires_grad for p in model.net.layer4.parameters())
    assert not model.net.layer4[0].bn1.training  # BatchNorm gelée : statistiques figées
    model.degeler(5)
    assert all(p.requires_grad for p in model.parameters())


def test_random_augment_garde_image_et_masque_alignes():
    import torch
    from mammo.data.transforms import RandomAugment

    torch.manual_seed(0)
    image = torch.zeros(1, 64, 64)
    image[:, 20:40, 20:40] = 0.6
    mask = (image > 0).float()
    img2, mask2 = RandomAugment()(image, mask)
    assert img2.shape == mask2.shape == (1, 64, 64)
    assert set(mask2.unique().tolist()) <= {0.0, 1.0}
    assert (img2[mask2 > 0] > 0).float().mean() > 0.95  # le masque suit l'image


def test_fit_par_etapes_passe_a_l_etape_suivante_sur_plateau():
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from mammo.training.loop import fit

    X, y = torch.rand(8, 4), torch.rand(8, 1)
    loader = DataLoader(TensorDataset(X, y), batch_size=8)
    model = torch.nn.Linear(4, 1)
    # étape 1 : progrès lent (+0.003 / epoch) -> gain sur 2 epochs < 0.01 -> étape 2 à l'epoch 4
    # étape 2 (dernière) : record puis rien -> arrêt après patience 3
    valeurs = iter([0.50, 0.503, 0.506, 0.509, 0.70, 0.69, 0.69, 0.69, 0.99])

    history = fit(model, loader, loader, torch.nn.MSELoss(), lambda m, l, d: next(valeurs),
                  epochs=9, lr=0.01, patience=3, device="cpu", monitor="metric",
                  etape=lambda m, k: None, n_etapes=2, plateau_etape=2, gain_min_etape=0.01)

    assert history["etape"] == [1, 1, 1, 2, 2, 2, 2, 2]
    assert history["best_epoch"] == 5  # meilleure epoch choisie sur tout l'entraînement


def test_pretrained_unet_forme_et_degel():
    import torch
    from mammo.models.segmentation import PretrainedUNet

    model = PretrainedUNet("resnet18", pretrained=False)
    out = model(torch.rand(2, 1, 64, 64))
    assert out.shape == (2, 1, 64, 64)  # même taille que l'entrée

    model.train()
    model.degeler(1)  # décodeur seul
    assert all(p.requires_grad for p in model.dec1.parameters())
    assert not any(p.requires_grad for p in model.layer4.parameters())


def test_evaluate_unet_detection():
    import numpy as np
    import torch
    from mammo.training.train_segmentation import evaluate_unet, make_seg_loader

    class Fixe(torch.nn.Module):  # "U-Net" qui prédit toujours la même carte
        def forward(self, x):
            out = torch.full((x.shape[0], 1, 32, 32), -10.0)
            out[:, :, 4:10, 4:10] = 10.0     # zone sur la lésion 1
            out[:, :, 24:28, 2:6] = 10.0     # fausse zone
            return out

    X = np.zeros((2, 32, 32), dtype=np.uint8)
    masks = np.zeros((2, 32, 32), dtype=np.uint8)
    masks[:, 5:8, 5:8] = 255       # lésion 1 : touchée
    masks[0, 20:23, 20:23] = 255   # lésion 2 (image 0) : ratée
    r = evaluate_unet(Fixe(), make_seg_loader(X, masks, 2), threshold=0.5, device=torch.device("cpu"))

    assert r["Detection"] == 2 / 3
    assert r["Fausses_zones_par_image"] == 1.0
