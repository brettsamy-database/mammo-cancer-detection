"""Courbes d'apprentissage et affichage image + masque."""

import matplotlib.pyplot as plt
import numpy as np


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
