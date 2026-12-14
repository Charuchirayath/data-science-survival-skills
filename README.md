# Data Science Survival Skills

Coursework from **Data Science Survival Skills**, Friedrich-Alexander-Universität Erlangen-Nürnberg (WS 2024/25), cleaned up and documented for this portfolio.

The homeworks cover the path from loading and visualising data to training neural networks and deploying them in an application. Every script runs on its own and writes the figures shown in its folder.

## Highlights

| | Homework | Result |
|---|---|---|
| ⭐ | [**HW 11: Fashion-MNIST classifier with a drag-and-drop app**](hw11-fashion-mnist-gui/) | CNN converted to TensorFlow Lite: **91.0% test accuracy at 230 KB**, deployed in a Kivy desktop app |
| ⭐ | [**HW 10: Making Python code faster**](hw10-code-optimisation/) | Profiling-guided fixes: image resizing **12× faster**, Pi approximation **91% faster** with Numba |
| | [HW 8: CNN for handwritten digits](hw08-mnist-cnn/) | **99.1% test accuracy** on MNIST |
| | [HW 7: Choosing a model that fits the data](hw07-regression-classification/) | OLS vs sine model, decision tree and RBF-kernel SVM |
| | [HW 6: IoU and data augmentation](hw06-iou-augmentation/) | IoU implemented from scratch; joint image and mask augmentation |
| | [HW 5: Dimensionality reduction and hypothesis testing](hw05-wine-dimensionality/) | PCA, t-SNE and UMAP; Kruskal-Wallis test (p = 0.0002) |
| | [HW 4: Data visualisation](hw04-census-visualisation/) | Histogram, donut and grouped bar charts of census data |
| | [HW 3: Working with image data](hw03-image-basics/) | Segmentation overlays; three RGB-to-grayscale methods |

<p float="left">
  <img src="hw11-fashion-mnist-gui/figures/app_demo.png" width="30%" />
  <img src="hw07-regression-classification/figures/model_fits.png" width="68%" />
</p>

**Other homeworks from this course, in their own repositories**
- HW 2: [python-math-quiz](https://github.com/Charuchirayath/python-math-quiz), a command-line quiz built with clean-code practices, packaging and unit tests
- HW 9: [tinyllama-telegram-bot](https://github.com/Charuchirayath/tinyllama-telegram-bot), a Telegram chatbot answered by a locally running language model

## Setup

```bash
pip install -r requirements.txt
```

Then place the datasets in `data/` as described in [data/README.md](data/README.md) and run any script from the repository root, for example:

```bash
python hw10-code-optimisation/hw10_optimisation.py
```

## Tools

Python · NumPy · pandas · scikit-learn · TensorFlow / Keras · TensorFlow Lite · OpenCV · Numba · Kivy · matplotlib · seaborn
