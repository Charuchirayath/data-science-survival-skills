# HW 8: Convolutional neural network for handwritten digits

**Task.** Build a given CNN architecture with `tf.keras.Sequential()`, train it on MNIST for 10 epochs and evaluate it.

| Stage | Layers | Output |
|---|---|---|
| 1 | Conv 3×3 (8 filters) + ReLU + max pooling | 14 × 14 × 8 |
| 2 | Conv 3×3 (16 filters) + ReLU + max pooling | 7 × 7 × 16 |
| 3 | Conv 3×3 (32 filters) + ReLU | 7 × 7 × 32 |
| 4 | Flatten | 1,568 |
| 5 | Dense (128) + ReLU + dropout 0.2 | 128 |
| 6 | Dense (10) + softmax | 10 |

208,010 trainable parameters, compiled with the Adam optimiser and sparse categorical cross-entropy.

## Result

**Test accuracy: 99.1%** on the 10,000 test images.

<p float="left">
  <img src="figures/training_loss.png" width="60%" />
  <img src="figures/random_sample.png" width="25%" />
</p>

## Concepts

- **Adam** combines momentum (a running average of past gradients) with an adaptive learning rate for every parameter, based on the first and second moments of the gradients. It usually trains quickly with little tuning.
- **Sparse categorical cross-entropy** is the loss for multi-class classification when the labels are plain integers (0 to 9) rather than one-hot vectors.
- **An epoch** is one complete pass through the training data. Training for 10 epochs means every training image is seen 10 times.
- **Five activation functions:** ReLU `max(0, x)`, sigmoid `1/(1+e⁻ˣ)`, tanh, softmax and leaky ReLU `max(αx, x)`.

## Run

```bash
python hw08-mnist-cnn/hw08_mnist_cnn.py
```

Uses `data/mnist.npz` if present, otherwise downloads MNIST through Keras.
