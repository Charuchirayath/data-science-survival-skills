"""Homework 6: Intersection over Union (IoU) and data augmentation.

1. IoU implemented without any library except numpy, evaluated on 100 pairs of
   ground-truth and predicted rectangles (x, y, width, height).
2. Joint augmentation of a MiniBAGLS image and its segmentation mask with albumentations.
"""
import json
from pathlib import Path

import albumentations as A
import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def load_rectangles(path: Path):
    """Read the two rectangle lists from the HDF5 container.

    The file was saved with the `flammkuchen` library, which stores every tuple as a
    group with its values as attributes i0..i3. `flammkuchen.load(path)` gives the same result.
    """
    with h5py.File(path, "r") as f:
        def read(name):
            group = f[name]
            return [tuple(float(group[f"i{k}"].attrs[f"i{j}"]) for j in range(4))
                    for k in range(len(group))]
        return read("ground_truth"), read("predicted")


def calculate_iou(rect1, rect2) -> float:
    """IoU of two axis-aligned rectangles given as (x, y, width, height)."""
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    inter_width = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
    inter_height = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter_area = inter_width * inter_height

    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def iou_task() -> np.ndarray:
    ground_truth, predicted = load_rectangles(ROOT / "data" / "rectangles_dsss.sec")
    scores = np.array([calculate_iou(gt, pr) for gt, pr in zip(ground_truth, predicted)])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(scores, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(scores.mean(), color="black", linestyle="--", label=f"mean = {scores.mean():.2f}")
    ax.set_xlabel("IoU score")
    ax.set_ylabel("Number of rectangle pairs")
    ax.set_title("Distribution of IoU scores (100 rectangle pairs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "iou_histogram.png", dpi=120)
    plt.close(fig)
    return scores


def augmentation_task(seed: int = 6) -> None:
    np.random.seed(seed)
    bagls = ROOT / "data" / "Mini_BAGLS_dataset"
    n = len(list(bagls.glob("*.meta")))
    idx = np.random.choice(n)                                # random sample, as in the task
    image = np.asarray(Image.open(bagls / f"{idx}.png").convert("RGB"))
    mask = np.asarray(Image.open(bagls / f"{idx}_seg.png").convert("L"))

    # The same geometric transform is applied to image and mask, so they stay aligned
    transform = A.Compose([
        A.Rotate(limit=30, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
    ], seed=seed)

    fig, axes = plt.subplots(2, 4, figsize=(10, 9))
    axes[0, 0].imshow(image); axes[0, 0].set_title("Original image")
    axes[1, 0].imshow(mask, cmap="gray"); axes[1, 0].set_title("Original mask")
    for k in range(1, 4):
        out = transform(image=image, mask=mask)
        axes[0, k].imshow(out["image"]); axes[0, k].set_title(f"Augmented image {k}")
        axes[1, k].imshow(out["mask"], cmap="gray"); axes[1, k].set_title(f"Augmented mask {k}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "augmentation.png", dpi=110)
    plt.close(fig)
    print(f"Augmented sample {idx}")


if __name__ == "__main__":
    s = iou_task()
    print(f"IoU: mean {s.mean():.3f}, median {np.median(s):.3f}, min {s.min():.3f}, max {s.max():.3f}")
    augmentation_task()
