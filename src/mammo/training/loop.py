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
        patience=5, device=None, weight_decay=0.0, lr_patience=None, lr_factor=0.5,
        monitor="loss", amp=False, etape=None, n_etapes=1, plateau_etape=3,
        gain_min_etape=0.0, min_delta=0.0):
    """Entraîne avec Adam et s'arrête quand le critère suivi sur la validation ne s'est pas
    amélioré depuis `patience` epochs ; le modèle repart avec les poids de la meilleure epoch.

    monitor : "loss" (loss de validation, à minimiser) ou "metric" (val_metric, à maximiser :
    AUC en classification, Dice en segmentation). Sert à l'early stopping, au choix de la
    meilleure epoch et au scheduler de learning rate.
    amp : précision mixte sur GPU (plus rapide, moins de mémoire).
    Entraînement par étapes (dégel sur plateau) : etape(model, k) est appelé au début de chaque
    epoch avec l'étape courante k = 1 ... n_etapes. On passe à l'étape suivante quand, DANS
    l'étape courante, le meilleur critère des plateau_etape dernières epochs ne dépasse pas de
    gain_min_etape le meilleur d'avant (progrès trop lent, stagnation ou baisse). À chaque
    passage le compteur de patience repart à zéro (chaque étape a le temps de s'adapter) et
    l'early stopping ne joue qu'à la dernière étape. La meilleure epoch reste choisie sur l'ensemble
    de l'entraînement. Avec n_etapes=1 (défaut) : early stopping classique.

    min_delta : progrès minimal du critère pour remettre à zéro les compteurs de plateau et de
    patience (sans lui, une AUC qui grignote 0.002 par epoch bloque une étape indéfiniment).

    lr_patience : si donné, le learning rate est multiplié par lr_factor quand le critère
    stagne depuis lr_patience epochs (à prendre < patience, pour qu'un lr plus
    petit ait le temps d'agir avant l'arrêt).

    val_metric(model, loader, device) -> float : métrique suivie sur la validation (AUC, Dice),
    toujours enregistrée dans l'historique.

    Renvoie history : train_loss, val_loss, val_metric (une valeur par epoch) et best_epoch.
    Avec monitor="metric", history["poids_min_loss"] et history["epoch_min_loss"] gardent en
    plus le modèle de plus petite loss de validation : un second candidat, moins sensible
    qu'une métrique bruitée à une epoch chanceuse.
    """

    device = torch.device(device) if device else get_device()
    print(f"Entraînement sur {device}")
    if monitor not in ("loss", "metric"):
        raise ValueError(f"monitor doit valoir 'loss' ou 'metric', pas {monitor!r}")
    model.to(device)
    amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if lr_patience:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min" if monitor == "loss" else "max", factor=lr_factor, patience=lr_patience)

    history = {"train_loss": [], "val_loss": [], "val_metric": []}
    signe = 1.0 if monitor == "loss" else -1.0  # on minimise signe * critère
    meilleur = float("inf")
    meilleurs_poids = None
    min_loss = float("inf")
    sans_amelioration = 0
    k, meilleur_etape = 1, float("inf")  # étape courante et meilleur critère dans cette étape
    scores_etape = []  # critère de chaque epoch de l'étape courante, orienté "plus grand = mieux"
    history["etape"] = []

    for epoch in range(1, epochs + 1):

        model.train()
        if etape is not None:
            etape(model, k)
        history["etape"].append(k)
        total = 0.0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(X), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(X)

        history["train_loss"].append(total / len(train_loader.dataset))
        history["val_loss"].append(mean_loss(model, val_loader, criterion, device))
        history["val_metric"].append(float(val_metric(model, val_loader, device)))

        lr_actuel = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{epochs}  loss train {history['train_loss'][-1]:.4f}  "
              f"val {history['val_loss'][-1]:.4f}  métrique val {history['val_metric'][-1]:.4f}  lr {lr_actuel:.1e}")

        critere = history["val_loss" if monitor == "loss" else "val_metric"][-1]
        if scheduler is not None:
            scheduler.step(critere)

        if monitor == "metric" and history["val_loss"][-1] < min_loss:
            min_loss = history["val_loss"][-1]
            history["poids_min_loss"] = copy.deepcopy(model.state_dict())
            history["epoch_min_loss"] = epoch

        if signe * critere < meilleur:
            meilleur = signe * critere
            meilleurs_poids = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch

        if k < n_etapes:
            scores_etape.append(-signe * critere)
            if len(scores_etape) > plateau_etape:
                gain = max(scores_etape[-plateau_etape:]) - max(scores_etape[:-plateau_etape])
                if gain < gain_min_etape:
                    k, meilleur_etape, sans_amelioration, scores_etape = k + 1, float("inf"), 0, []
                    if scheduler is not None:  # le nouveau régime repart sans "mauvaises epochs"
                        scheduler.num_bad_epochs = 0
                        scheduler.best = scheduler.mode_worse
                    print(f"  plateau (gain {gain:+.4f} sur {plateau_etape} epochs) : "
                          f"passage à l'étape {k}/{n_etapes}")
            continue

        if signe * critere < meilleur_etape - min_delta:
            meilleur_etape = signe * critere
            sans_amelioration = 0
        else:
            sans_amelioration += 1
            if sans_amelioration >= patience:
                nom = "la loss de validation" if monitor == "loss" else "la métrique de validation"
                print(f"Early stopping : pas d'amélioration de {nom} depuis {patience} epochs")
                break

    model.load_state_dict(meilleurs_poids)

    return history
