"""Homework 7: choosing a model that fits the data.

regression_1   noisy data with a periodic shape -> ordinary least squares (original choice)
               and a sine fit (revisited)
regression_2   non-linear, step-like data -> decision tree regression
classification two clusters, not linearly separable -> SVM with RBF kernel
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import curve_fit
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def main() -> None:
    reg1 = pd.read_csv(DATA / "regression_1.csv")
    reg2 = pd.read_csv(DATA / "regression_2.csv")
    clf_data = pd.read_csv(DATA / "classification.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1) Original choice: OLS, which minimises the sum of squared residuals.
    #    Revisited: the points follow a periodic shape, so a sine model fits much better.
    X1 = sm.add_constant(reg1["x1"])
    ols = sm.OLS(reg1["x2"], X1).fit()
    print(f"OLS: x2 = {ols.params['const']:.3f} + {ols.params['x1']:.3f} * x1, R^2 = {ols.rsquared:.3f}")

    def sine(x, a, f, phi, c):
        return a * np.sin(2 * np.pi * f * x + phi) + c

    (a, f, phi, c), _ = curve_fit(sine, reg1["x1"], reg1["x2"], p0=[2, 1 / 6, 0, 0])
    residuals = reg1["x2"] - sine(reg1["x1"], a, f, phi, c)
    r2_sine = 1 - residuals.var() / reg1["x2"].var()
    print(f"Sine fit: amplitude {a:.2f}, period {1 / f:.2f}, R^2 = {r2_sine:.3f}")

    xs = np.linspace(reg1["x1"].min(), reg1["x1"].max(), 300)
    axes[0].scatter(reg1["x1"], reg1["x2"], s=15, label="Data")
    axes[0].plot(xs, ols.params["const"] + ols.params["x1"] * xs, "r--",
                 label=f"OLS line (R² = {ols.rsquared:.2f})")
    axes[0].plot(xs, sine(xs, a, f, phi, c), "g", label=f"Sine fit (R² = {r2_sine:.2f})")
    axes[0].set_title("regression_1: linear vs sine model")

    # 2) Non-linear, step-like data: a shallow decision tree fits piecewise-constant steps
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(reg2[["x1"]], reg2["x2"])
    xs = pd.DataFrame({"x1": np.linspace(reg2["x1"].min(), reg2["x1"].max(), 500)})
    print(f"Decision tree: R^2 = {tree.score(reg2[['x1']], reg2['x2']):.3f}")
    axes[1].scatter(reg2["x1"], reg2["x2"], s=15, label="Data")
    axes[1].plot(xs["x1"], tree.predict(xs), "r", label="Decision tree (depth 3)")
    axes[1].set_title("regression_2: decision tree regression")

    # 3) Two clusters: an RBF-kernel SVM gives a flexible, maximum-margin boundary
    X, y = clf_data[["x1", "x2"]].values, clf_data["label"].values
    svm = SVC(kernel="rbf", C=1.0, gamma="scale").fit(X, y)
    print(f"SVM (RBF): training accuracy = {svm.score(X, y):.3f}")
    pad = 1.0
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 400),
                         np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 400))
    zz = svm.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[2].contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm")
    axes[2].scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12, edgecolors="k", linewidths=0.3)
    axes[2].set_title("classification: SVM with RBF kernel")

    for ax in axes:
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
    axes[0].legend(); axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "model_fits.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
