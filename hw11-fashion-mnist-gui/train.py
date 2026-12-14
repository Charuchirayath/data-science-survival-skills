"""Homework 11, part 1: train a CNN on Fashion-MNIST and convert it to TensorFlow Lite.

Architecture (225,418 parameters):
  Conv2D(32, 3x3) -> BatchNorm -> MaxPool
  Conv2D(64, 3x3) -> BatchNorm -> MaxPool
  Flatten -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(10, softmax)
"""
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fashion-mnist"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
SEED = 42
EPOCHS = 12

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _read_idx(path: Path, offset: int) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_fashion_mnist():
    """Load Fashion-MNIST from data/fashion-mnist/ if present, otherwise through Keras."""
    if not (DATA / "train-images-idx3-ubyte.gz").exists():
        return tf.keras.datasets.fashion_mnist.load_data()
    x_train = _read_idx(DATA / "train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_train = _read_idx(DATA / "train-labels-idx1-ubyte.gz", 8)
    x_test = _read_idx(DATA / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_test = _read_idx(DATA / "t10k-labels-idx1-ubyte.gz", 8)
    return (x_train, y_train), (x_test, y_test)


def build_model() -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()
    x_train = (x_train / 255.0)[..., np.newaxis].astype("float32")
    x_test = (x_test / 255.0)[..., np.newaxis].astype("float32")

    model = build_model()
    model.summary()
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=64,
                        validation_split=1 / 15, verbose=2)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Keras model test accuracy: {test_acc:.4f}")

    # Convert to TensorFlow Lite with default (dynamic-range) quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    (HERE / "fashion_mnist.tflite").write_bytes(tflite_model)

    # Check the converted model on the full test set
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    correct = 0
    for img, label in zip(x_test, y_test):
        interpreter.set_tensor(inp["index"], img[np.newaxis])
        interpreter.invoke()
        correct += int(np.argmax(interpreter.get_tensor(out["index"])) == label)
    tflite_acc = correct / len(x_test)
    print(f"TFLite model test accuracy: {tflite_acc:.4f}, size {len(tflite_model) / 1024:.0f} KB")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, EPOCHS + 1)
    axes[0].plot(epochs, history.history["accuracy"], marker="o", label="Training")
    axes[0].plot(epochs, history.history["val_accuracy"], marker="o", label="Validation")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(epochs, history.history["loss"], marker="o", label="Training")
    axes[1].plot(epochs, history.history["val_loss"], marker="o", label="Validation")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "training_history.png", dpi=120)
    plt.close(fig)

    with open(HERE / "results.json", "w") as f:
        json.dump({"test_accuracy_keras": round(test_acc, 4),
                   "test_accuracy_tflite": round(tflite_acc, 4),
                   "tflite_size_kb": round(len(tflite_model) / 1024),
                   "final_val_accuracy": round(history.history["val_accuracy"][-1], 4),
                   "parameters": model.count_params()}, f, indent=2)


if __name__ == "__main__":
    main()
