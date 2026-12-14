"""Homework 4: data visualisation of the census income dataset.

(A) horizontal histogram of respondent age with a KDE curve
(B) donut chart of relationship status
(C) horizontal grouped bar chart of education level by salary bracket
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "census_income_dataset.csv", index_col=0)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()                       # values come with a leading space
    return df


def main() -> None:
    df = load()
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), gridspec_kw={"width_ratios": [1, 1, 1.3]})

    # (A) Age distribution: horizontal histogram with a density curve
    sns.histplot(data=df, y="AGE", bins=30, kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title("(A) Age distribution of respondents")
    axes[0].set_xlabel("Number of respondents")
    axes[0].set_ylabel("Age (years)")

    # (B) Relationship status as a donut chart
    counts = df["RELATIONSHIP"].value_counts()
    wedges, _, _ = axes[1].pie(counts, autopct="%1.1f%%", startangle=90, pctdistance=0.8,
                               wedgeprops={"width": 0.4, "edgecolor": "white"},
                               colors=sns.color_palette("Set2", len(counts)))
    axes[1].legend(wedges, counts.index, loc="center", frameon=False, fontsize=9)
    axes[1].set_title("(B) Relationship status")

    # (C) Education level by salary bracket, ordered by years of education
    order = df.groupby("EDUCATION")["EDUCATION-NUM"].first().sort_values().index
    sns.countplot(data=df, y="EDUCATION", hue="SALARY", order=order, ax=axes[2],
                  palette=["#8da0cb", "#fc8d62"])
    axes[2].set_title("(C) Education level by salary bracket")
    axes[2].set_xlabel("Number of respondents")
    axes[2].set_ylabel("")

    fig.tight_layout()
    fig.savefig(OUT / "census_visualisation.png", dpi=110)
    plt.close(fig)
    print(f"{len(df)} respondents, figure written to {OUT}")


if __name__ == "__main__":
    main()
