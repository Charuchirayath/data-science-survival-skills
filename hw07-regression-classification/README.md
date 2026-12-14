# HW 7: Choosing a model that fits the data

**Task.** Inspect three datasets, decide what kind of data each one is, and fit a suitable regression line or decision boundary.

![Model fits for the three datasets](figures/model_fits.png)

| Dataset | What the data looks like | Model | Fit |
|---|---|---|---|
| `regression_1` | Noisy values following a periodic, wave-like shape | OLS line (original choice), then a sine model | R² 0.37 → 0.89 |
| `regression_2` | Flat, then a steep rise, then flat again | Decision tree regression (depth 3) | R² 0.98 |
| `classification` | Two compact, well-separated clusters | SVM with RBF kernel | 100% training accuracy |

**regression_1.** The original solution fitted a straight line with ordinary least squares. Looking at the residuals again, the points clearly follow a wave, and a sine model `a·sin(2πfx + φ) + c` explains 89% of the variance instead of 37%. Both are shown, because the comparison is the more useful lesson: check the shape of the data before choosing the model.

**regression_2.** A shallow decision tree fits piecewise-constant steps without any feature engineering, which matches the step-like transition. Limiting the depth keeps it from chasing individual noisy points.

**classification.** An SVM with an RBF kernel finds the boundary with the largest margin between the classes and can bend where needed, so it would also cope with less cleanly separated data.

## Run

```bash
python hw07-regression-classification/hw07_models.py
```

Needs the three course CSV files in `data/` (see [data/README.md](../data/README.md)).
