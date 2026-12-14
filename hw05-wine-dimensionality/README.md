# HW 5: Dimensionality reduction and hypothesis testing

**Task.** Project the red wine quality dataset (1,599 wines, 11 physico-chemical features) to two dimensions, then formulate and test a hypothesis.

## PCA, t-SNE and UMAP

Features are standardised first; colour shows the quality rating (3 to 8).

![PCA, t-SNE and UMAP of the wine dataset](figures/wine_embeddings.png)

PCA, being linear, mostly shows one large cloud. t-SNE and UMAP preserve local neighbourhoods and show that higher-rated wines tend to cluster in the lower region, although the quality groups overlap strongly.

## Hypothesis test

- **H₀:** pH has the same distribution in every quality group.
- **H₁:** pH differs between quality groups.
- **Test:** Kruskal-Wallis H test. It compares the groups without assuming normal distributions. A Shapiro-Wilk check rejects normality of pH for three of the six quality groups (ratings 4, 6 and 7, p < 0.05), so a one-way ANOVA would not be appropriate.

| H statistic | p-value | Decision (α = 0.05) |
|---|---|---|
| 23.74 | 0.00024 | Reject H₀: pH differs significantly between quality ratings |

## Run

```bash
python hw05-wine-dimensionality/hw05_wine.py
```

Needs `data/winequality-red.csv` (see [data/README.md](../data/README.md)).
