"""Courbes d'apprentissage, courbes ROC / précision-rappel, affichage image + masque et grilles d'erreurs."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from mammo.evaluation.metrics import scores_au_seuil


def _terminer(fig, save_path, show):
    """Enregistre la figure si demandé, puis l'affiche (notebook) ou la ferme (script)."""

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=120)

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_history(history, save_path=None):
    """history : dict de listes, ex. {"loss": [...], "accuracy": [...]}."""

    fig, axes = plt.subplots(1, len(history), figsize=(6 * len(history), 4))
    axes = np.atleast_1d(axes)

    for ax, (nom, valeurs) in zip(axes, history.items()):
        ax.plot(valeurs)
        ax.set_title(nom)
        ax.set_xlabel("Itérations / epochs")
        ax.set_ylabel(nom)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=120)

    plt.show()


def plot_learning_curves(history, metric_name="métrique de validation", save_path=None, show=True):
    """Loss train / validation par epoch et métrique de validation ;
    la meilleure epoch (celle des poids gardés) est en pointillés."""

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()

    ax_metric.plot(epochs, history["val_metric"])
    ax_metric.set_ylabel(metric_name)

    for ax in (ax_loss, ax_metric):
        ax.axvline(history["best_epoch"], color="gray", linestyle="--")
        ax.set_xlabel("epoch")

    _terminer(fig, save_path, show)


def plot_roc_pr(y_true, probas, seuil=None, save_path=None, show=True):
    """Courbes ROC et précision-rappel, avec le point de fonctionnement au seuil choisi."""

    fpr, tpr, _ = roc_curve(y_true, probas)
    precision, recall, _ = precision_recall_curve(y_true, probas)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_roc.plot(fpr, tpr)
    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":")
    ax_roc.set_xlabel("1 - spécificité (taux de faux positifs)")
    ax_roc.set_ylabel("sensibilité (rappel)")
    ax_roc.set_title("ROC")

    ax_pr.plot(recall, precision)
    ax_pr.set_xlabel("rappel")
    ax_pr.set_ylabel("précision")
    ax_pr.set_title("Précision-rappel")

    if seuil is not None:
        s = scores_au_seuil(y_true, probas, seuil)
        ax_roc.plot(1 - s["Specificity"], s["Recall"], "o", color="red", label=f"seuil {seuil:.3f}")
        ax_pr.plot(s["Recall"], s["Precision"], "o", color="red")
        ax_roc.legend(loc="lower right")

    _terminer(fig, save_path, show)


def show_image_mask(img, mask, titre=None):
    """Image, masque, puis masque superposé en rouge sur l'image."""

    img_np = np.array(img)
    mask_np = np.array(mask)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_np, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Image")

    axes[1].imshow(mask_np, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Masque")

    axes[2].imshow(img_np, cmap="gray", vmin=0, vmax=255)
    axes[2].imshow(np.ma.masked_where(mask_np == 0, mask_np), cmap="autumn", alpha=0.5)
    axes[2].set_title("Superposition")

    for ax in axes:
        ax.axis("off")

    if titre:
        fig.suptitle(titre)

    plt.show()


def grille_erreurs(images, masks, y_true, y_pred, probas, kind="FN", n=12, noms=None,
                   save_path=None, show=True):
    """Les erreurs les plus franches : faux négatifs (cancers manqués, plus faible probabilité
    d'abord) ou faux positifs (images saines, plus forte probabilité d'abord).
    Contour rouge = vraie lésion."""

    y_true, y_pred, probas = np.asarray(y_true), np.asarray(y_pred), np.asarray(probas)

    if kind == "FN":
        idx = np.where((y_true == 1) & (y_pred == 0))[0]
        idx = idx[np.argsort(probas[idx])][:n]
        titre = "Faux négatifs (cancers manqués)"
    else:
        idx = np.where((y_true == 0) & (y_pred == 1))[0]
        idx = idx[np.argsort(-probas[idx])][:n]
        titre = "Faux positifs (fausses alertes)"

    if len(idx) == 0:
        print(f"{titre} : aucun")
        return

    cols = min(6, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.4 * rows), squeeze=False)

    for ax in axes.ravel():
        ax.axis("off")

    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        if masks is not None and masks[i].any():
            ax.contour(masks[i] > 0, levels=[0.5], colors="red", linewidths=0.8)
        nom = noms[i] if noms is not None else f"#{i}"
        ax.set_title(f"{nom}\np = {probas[i]:.2f}", fontsize=8)

    fig.suptitle(titre)
    _terminer(fig, save_path, show)
