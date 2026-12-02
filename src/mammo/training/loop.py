"""Boucle d'entraînement commune à la classification et à la segmentation :
validation à chaque epoch, early stopping, retour aux poids de la meilleure epoch."""

import copy

import torch


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def mean_loss(model, loader, criterion, device):
    """Loss moyenne par image sur tout le loader (mode évaluation : pas de dropout)."""

    model.eval()
    total = 0.0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        total += criterion(model(X), y).item() * len(X)

    return total / len(loader.dataset)


def fit(model, train_loader, val_loader, criterion, val_metric, epochs=50, lr=0.001,
        patience=5, device=None):
    """Entraîne avec Adam et s'arrête quand la loss de validation ne s'est pas améliorée
    depuis `patience` epochs ; le modèle repart avec les poids de la meilleure epoch.

    val_metric(model, loader, device) -> float : métrique suivie sur la validation (AUC, Dice),
    enregistrée dans l'historique mais pas utilisée pour décider de l'arrêt.

    Renvoie history : train_loss, val_loss, val_metric (une valeur par epoch) et best_epoch.
    """

    device = device or get_device()
    print(f"Entraînement sur {device}")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_metric": []}
    meilleure_loss = float("inf")
    meilleurs_poids = None
    sans_amelioration = 0

    for epoch in range(1, epochs + 1):

        model.train()
        total = 0.0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(X)

        history["train_loss"].append(total / len(train_loader.dataset))
        history["val_loss"].append(mean_loss(model, val_loader, criterion, device))
        history["val_metric"].append(float(val_metric(model, val_loader, device)))

        print(f"Epoch {epoch}/{epochs}  loss train {history['train_loss'][-1]:.4f}  "
              f"val {history['val_loss'][-1]:.4f}  métrique val {history['val_metric'][-1]:.4f}")

        if history["val_loss"][-1] < meilleure_loss:
            meilleure_loss = history["val_loss"][-1]
            meilleurs_poids = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            sans_amelioration = 0
        else:
            sans_amelioration += 1
            if sans_amelioration >= patience:
                print(f"Early stopping : pas d'amélioration de la loss de validation depuis {patience} epochs")
                break

    model.load_state_dict(meilleurs_poids)

    return history
