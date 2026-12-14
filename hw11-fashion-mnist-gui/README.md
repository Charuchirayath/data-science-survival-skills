# HW 11: Fashion-MNIST classifier with a drag-and-drop app

**Task.** Train a neural network that classifies clothing images, convert it to TensorFlow Lite, and build a GUI where users drag an image in and see the predicted class.

<img src="figures/app_demo.png" width="360" />

## Pipeline

1. **Train** a CNN on the 60,000 Fashion-MNIST training images ([`train.py`](train.py)).
2. **Convert** it to TensorFlow Lite with dynamic-range quantization, then check the converted model on all 10,000 test images.
3. **Deploy** it in a Kivy desktop app ([`app.py`](app.py)). The app pads, resizes and (if needed) inverts any photo to match the 28×28 Fashion-MNIST format before classifying it.

## Model

| Layer | Output | Parameters |
|---|---|---|
| Conv 3×3 (32) + batch norm + max pooling | 13 × 13 × 32 | 448 |
| Conv 3×3 (64) + batch norm + max pooling | 5 × 5 × 64 | 18,752 |
| Flatten + dense (128, ReLU) + dropout | 128 | 204,928 |
| Dense (10, softmax) | 10 | 1,290 |

225,418 parameters in total, trained for 12 epochs with the Adam optimiser.

## Results

| | Test accuracy | Size |
|---|---|---|
| Keras model | 91.1% | about 880 KB of weights |
| TensorFlow Lite model (quantized) | **91.0%** | **230 KB** |

Quantization makes the model about four times smaller and costs only 0.03 percentage points of accuracy, which matters when a model has to run on small devices.

![Training and validation curves](figures/training_history.png)

From about epoch 7 the validation loss stops falling while the training loss keeps dropping, a sign of the model starting to overfit. Early stopping or more augmentation would be the next step.

## Run

```bash
python hw11-fashion-mnist-gui/train.py   # trains the model and writes fashion_mnist.tflite
python hw11-fashion-mnist-gui/app.py     # opens the drag-and-drop window
```

`train.py` uses the files in `data/fashion-mnist/` if present, otherwise it downloads the dataset through Keras. The trained `fashion_mnist.tflite` is included, so the app also runs without training first.
