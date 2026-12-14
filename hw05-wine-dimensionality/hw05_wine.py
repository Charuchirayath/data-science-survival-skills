"""Homework 5: dimensionality reduction and a hypothesis test on red wine quality data.

1. Project the 11 physico-chemical features to 2D with PCA, t-SNE and UMAP.
2. Test whether pH differs between quality ratings (Kruskal-Wallis H test).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
SEED = 42


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "winequality-red.csv")
    X = StandardScaler().fit_transform(df.drop(columns="quality"))
    y = df["quality"]

    embeddings = {
        "PCA": PCA(n_components=2, random_state=SEED).fit_transform(X),
        "t-SNE": TSNE(n_components=2, random_state=SEED, init="pca").fit_transform(X),
        "UMAP": UMAP(n_components=2, random_state=SEED).fit_transform(X),
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (name, emb) in zip(axes, embeddings.items()):
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="viridis", s=8, alpha=0.8)
        ax.set_title(f"{name} of the red wine dataset")
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axes, label="Quality rating", shrink=0.85)
    fig.savefig(OUT / "wine_embeddings.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # H0: pH has the same distribution in every quality group.
    # Kruskal-Wallis is used because it needs neither normality nor equal variances.
    groups = [g["pH"].values for _, g in df.groupby("quality")]
    h, p = stats.kruskal(*groups)
    print(f"Kruskal-Wallis H = {h:.3f}, p = {p:.2e}")
    print("Reject H0: pH differs between quality ratings" if p < 0.05 else "Cannot reject H0")


if __name__ == "__main__":
    main()
