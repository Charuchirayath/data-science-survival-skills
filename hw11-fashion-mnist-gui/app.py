"""Homework 11, part 2: a drag-and-drop GUI for the Fashion-MNIST classifier.

Drag an image file onto the window: the app shows the image and the predicted
clothing class from the TensorFlow Lite model. Run train.py first to create
fashion_mnist.tflite.
"""
from pathlib import Path

import numpy as np
from kivy.app import App
from kivy.core.window import Window
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image as KivyImage
from kivy.uix.label import Label
from PIL import Image, ImageOps

try:                                       # small runtime package, if installed
    from tflite_runtime.interpreter import Interpreter
except ImportError:                        # otherwise the interpreter that ships with TensorFlow
    from tensorflow.lite.python.interpreter import Interpreter

MODEL_PATH = Path(__file__).resolve().parent / "fashion_mnist.tflite"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def preprocess(path: str) -> np.ndarray:
    """Turn any photo into a 28x28 grayscale image like Fashion-MNIST.

    Fashion-MNIST shows light clothing on a black background, so photos with a light
    background are inverted first.
    """
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    img = ImageOps.pad(img, (max(img.size),) * 2, color=255 if np.mean(img) > 127 else 0)
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.asarray(img, dtype="float32") / 255.0
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    return arr.reshape(1, 28, 28, 1)


class Classifier:
    def __init__(self, model_path: Path):
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]

    def predict(self, image: np.ndarray) -> tuple[str, float]:
        self.interpreter.set_tensor(self.inp["index"], image)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.out["index"])[0]
        k = int(np.argmax(probs))
        return CLASS_NAMES[k], float(probs[k])


class DropLayout(BoxLayout):
    def __init__(self, classifier: Classifier, **kwargs):
        super().__init__(orientation="vertical", padding=20, spacing=10, **kwargs)
        self.classifier = classifier
        self.image = KivyImage(size_hint=(1, 0.8))
        self.label = Label(text="Drag and drop an image of clothing here",
                           font_size=22, size_hint=(1, 0.2))
        self.add_widget(self.image)
        self.add_widget(self.label)
        Window.bind(on_drop_file=self.on_file_drop)

    def on_file_drop(self, window, file_path, x, y):
        path = file_path.decode("utf-8") if isinstance(file_path, bytes) else file_path
        try:
            name, confidence = self.classifier.predict(preprocess(path))
        except Exception as exc:                      # e.g. a file that is not an image
            self.label.text = f"Could not read this file: {exc}"
            return
        self.image.source = path
        self.label.text = f"Prediction: {name} ({confidence:.0%})"


class FashionApp(App):
    title = "Fashion-MNIST classifier"

    def build(self):
        if not MODEL_PATH.exists():
            raise SystemExit("Model not found. Run train.py first to create fashion_mnist.tflite.")
        return DropLayout(Classifier(MODEL_PATH))


if __name__ == "__main__":
    FashionApp().run()
