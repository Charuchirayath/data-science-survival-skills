"""Homework 3: working with image data.

1. Load four images of the MiniBAGLS glottis segmentation dataset together with
   their segmentation masks and metadata, and plot the masks overlaid on the images.
2. Convert an RGB image to grayscale with the lightness, average and luminosity methods.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BAGLS_DIR = ROOT / "data" / "Mini_BAGLS_dataset"
LEAVES = ROOT / "data" / "leaves.jpg"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def load_sample(idx: int):
    """Return image, segmentation mask and metadata for one MiniBAGLS sample."""
    image = np.asarray(Image.open(BAGLS_DIR / f"{idx}.png").convert("RGB"))
    mask = np.asarray(Image.open(BAGLS_DIR / f"{idx}_seg.png").convert("L")) > 0
    with open(BAGLS_DIR / f"{idx}.meta", encoding="utf-8") as f:
        meta = json.load(f)
    return image, mask, meta


def plot_overlays(indices) -> None:
    fig, axes = plt.subplots(1, len(indices), figsize=(12, 6))
    for ax, idx in zip(axes, indices):
        image, mask, meta = load_sample(idx)
        overlay = np.ma.masked_where(~mask, mask)          # show only the glottis area
        ax.imshow(image)
        ax.imshow(overlay, cmap="autumn", alpha=0.6)
        ax.set_title(meta["Subject disorder status"], fontsize=8, wrap=True)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "bagls_overlays.png", dpi=120)
    plt.close(fig)


def to_grayscale(rgb: np.ndarray, method: str) -> np.ndarray:
    rgb = rgb.astype(float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if method == "lightness":
        return (rgb.max(axis=-1) + rgb.min(axis=-1)) / 2
    if method == "average":
        return (r + g + b) / 3
    if method == "luminosity":                              # weights follow human colour sensitivity
        return 0.21 * r + 0.72 * g + 0.07 * b
    raise ValueError(method)


def plot_grayscale() -> None:
    rgb = np.asarray(Image.open(LEAVES).convert("RGB"))
    methods = ["lightness", "average", "luminosity"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    for ax, m in zip(axes[1:], methods):
        ax.imshow(to_grayscale(rgb, m), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{m.capitalize()} method")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "grayscale_methods.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    # Pick four random frames in which the glottis is open, so the mask is visible
    open_glottis = [i for i in range(len(list(BAGLS_DIR.glob("*.meta"))))
                    if load_sample(i)[1].sum() > 50]
    indices = rng.choice(open_glottis, size=4, replace=False)
    print("Samples:", indices.tolist())
    plot_overlays(indices)
    plot_grayscale()
    print("Figures written to", OUT)
