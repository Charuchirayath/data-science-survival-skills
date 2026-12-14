"""Homework 8: a convolutional neural network for handwritten digits (MNIST).

Architecture given in the task (input 28x28x1):
  Stage 1  Conv3x3 (8)  + ReLU + MaxPool  -> 14x14
  Stage 2  Conv3x3 (16) + ReLU + MaxPool  -> 7x7
  Stage 3  Conv3x3 (32) + ReLU            -> 7x7
  Stage 4  Flatten                        -> 1568
  Stage 5  Dense (128) + ReLU + Dropout(0.2)
  Stage 6  Dense (10) + Softmax
Compiled with adam / sparse_categorical_crossentropy and trained for 10 epochs.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
SEED = 42


def load_mnist():
    """Load MNIST from data/mnist.npz if present, otherwise download it through Keras."""
    local = ROOT / "data" / "mnist.npz"
    if local.exists():
        with np.load(local) as d:
            return (d["x_train"], d["y_train"]), (d["x_test"], d["y_test"])
    return tf.keras.datasets.mnist.load_data()


def build_model() -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_train = (x_train / 255.0)[..., np.newaxis].astype("float32")
    x_test = (x_test / 255.0)[..., np.newaxis].astype("float32")

    # A random sample with its label
    i = np.random.default_rng(SEED).integers(len(x_train))
    plt.figure(figsize=(3, 3))
    plt.imshow(x_train[i, ..., 0], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
    plt.savefig(OUT / "random_sample.png", dpi=120, bbox_inches="tight")
    plt.close()

    model = build_model()
    model.summary()
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["acc"])
    history = model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=2)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, 11), history.history["loss"], marker="o")
    plt.xlabel("Epoch"); plt.ylabel("Training loss")
    plt.title(f"Training loss (test accuracy {test_acc:.2%})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "training_loss.png", dpi=120)
    plt.close()

    with open(HERE / "results.json", "w") as f:
        json.dump({"test_accuracy": round(test_acc, 4), "test_loss": round(test_loss, 4),
                   "training_loss": [round(v, 4) for v in history.history["loss"]]}, f, indent=2)


if __name__ == "__main__":
    main()
