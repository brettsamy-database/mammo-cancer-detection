"""Démo interactive (Gradio) de la méthode retenue : U-Net + classifieur de patch + classifieur
d'image entière, sur une mammographie CBIS-DDSM au format JPEG d'origine.

    pip install -r demo/requirements.txt
    python demo/app.py            # puis ouvrir http://127.0.0.1:7860

Il faut les checkpoints (non versionnés) : les entraîner avec les commandes du README.
Outil d'étude uniquement : ce n'est PAS un dispositif médical.
"""

import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "scripts"))

from mammo.evaluation.pipeline import analyser_mammographie  # noqa: E402
from mammo.training.loop import get_device  # noqa: E402
from mammo.utils.config import load_config, project_path  # noqa: E402
from train import build_model  # noqa: E402

CHECKPOINTS = {
    "image": load_config(RACINE / "configs/cnn_cbis_resnet18_v2.yaml")["checkpoint"],
    "patch": load_config(RACINE / "configs/patch_cbis_resnet18_unet.yaml")["checkpoint"],
    "unet": "checkpoints/unet_cbis_resnet34_minloss.pt",
}

Image.MAX_IMAGE_PIXELS = None
DEVICE = get_device()


def charger(chemin):
    ckpt = torch.load(project_path(chemin), map_location=DEVICE, weights_only=False)
    model = build_model(ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval(), ckpt


MODELES = {nom: charger(chemin) for nom, chemin in CHECKPOINTS.items()}
SEUIL_UNET = MODELES["unet"][1]["threshold"]


def superposer(img512, carte, zones):
    """Image 512 en gris, carte du U-Net en rouge transparent, zones encadrées et numérotées."""

    rgb = np.stack([img512] * 3, axis=-1).astype(np.float32)
    rgb[..., 0] = np.clip(rgb[..., 0] + 160 * carte, 0, 255)
    out = Image.fromarray(rgb.astype(np.uint8))
    dessin = ImageDraw.Draw(out)
    for i, ((h, b, g, d), _, p) in enumerate(zones, start=1):
        couleur = (255, 60, 60) if p >= 0.5 else (255, 200, 0)
        dessin.rectangle([g, h, d, b], outline=couleur, width=2)
        dessin.text((g + 2, max(0, h - 12)), f"{i}: {p:.2f}", fill=couleur)
    return out


def analyser(image):
    if image is None:
        return None, [], "Charger une mammographie."

    img = np.array(Image.fromarray(image).convert("L"))
    r = analyser_mammographie(img, MODELES["unet"][0], MODELES["image"][0], MODELES["patch"][0],
                              DEVICE, seuil=SEUIL_UNET, top_k=3)
    galerie = [(Image.fromarray(p), f"zone {i} : malignité {z[2]:.2f}")
               for i, (p, z) in enumerate(zip(r["patchs"], r["zones"]), start=1)]
    texte = (f"### Score final : {r['score_final']:.2f}\n"
             f"- image entière (ResNet18, 512 px) : {r['score_image']:.2f}\n"
             f"- pipeline U-Net + patch (zone la plus suspecte) : {r['score_pipeline']:.2f}\n\n"
             "Score entre 0 (bénin) et 1 (malin), à comparer entre images (AUC test 0,70), "
             "pas une probabilité calibrée. **Outil d'étude, pas un dispositif médical.**")
    return superposer(r["img512"], r["carte"], r["zones"]), galerie, texte


with gr.Blocks(title="Mammographie : maligne ou bénigne ?") as demo:
    gr.Markdown("## Mammographie CBIS-DDSM : lésion maligne ou bénigne ?\n"
                "Charger le JPEG d'origine d'une mammographie (vue CC ou MLO). Le U-Net propose "
                "jusqu'à 3 zones suspectes, chaque zone est découpée à pleine résolution et jugée "
                "par le classifieur de patch ; le score final est la moyenne avec le classifieur "
                "d'image entière.")
    with gr.Row():
        entree = gr.Image(label="Mammographie (JPEG d'origine)", type="numpy", image_mode="L")
        sortie = gr.Image(label="Carte du U-Net et zones (rouge : malignité ≥ 0,5)")
    bouton = gr.Button("Analyser", variant="primary")
    with gr.Row():
        galerie = gr.Gallery(label="Zones à pleine résolution", columns=3, height=260)
        resultat = gr.Markdown()
    bouton.click(analyser, inputs=entree, outputs=[sortie, galerie, resultat])


if __name__ == "__main__":
    demo.launch()
