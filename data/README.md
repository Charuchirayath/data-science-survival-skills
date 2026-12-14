# Data

The datasets are not stored in this repository. Place the files in this folder as shown below.

```
data/
├── Mini_BAGLS_dataset/        HW 3, HW 6
├── leaves.jpg                 HW 3
├── census_income_dataset.csv  HW 4
├── winequality-red.csv        HW 5
├── rectangles_dsss.sec        HW 6
├── regression_1.csv           HW 7
├── regression_2.csv           HW 7
├── classification.csv         HW 7
├── mnist.npz                  HW 8 (optional, downloaded automatically otherwise)
└── fashion-mnist/             HW 11 (optional, downloaded automatically otherwise)
```

| Data | Source |
|---|---|
| MiniBAGLS | A subset of the [Benchmark for Automatic Glottis Segmentation (BAGLS)](https://www.bagls.org/), provided in the course |
| Census income | [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) (test split) |
| Red wine quality | [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality) |
| MNIST, Fashion-MNIST | Loaded through `tf.keras.datasets` |
| `leaves.jpg`, `rectangles_dsss.sec`, `regression_*.csv`, `classification.csv` | Provided in the course |
