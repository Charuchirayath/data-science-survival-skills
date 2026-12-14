# HW 6: Intersection over Union and data augmentation

## IoU from scratch

**Task.** Implement the IoU score using no library except numpy, and evaluate it on 100 pairs of ground-truth and predicted rectangles given as `(x, y, width, height)`.

```python
def calculate_iou(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    inter_width = max(0.0, min(x1 + w1, x2 + w2) - max(x1, x2))
    inter_height = max(0.0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter_area = inter_width * inter_height
    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0
```

![Histogram of IoU scores](figures/iou_histogram.png)

The mean IoU is 0.21 and the best pair reaches 0.68. Most predictions overlap their ground truth only weakly; with the common detection threshold of IoU ≥ 0.5, only a small share would count as correct.

## Data augmentation

**Task.** Pick a random MiniBAGLS image with its segmentation mask and augment both with the `albumentations` library.

Rotation, horizontal flip and brightness/contrast changes are combined in one pipeline. The geometric transforms are applied identically to image and mask, so the mask stays aligned with the glottis; the brightness change affects only the image.

![Augmented image and mask pairs](figures/augmentation.png)

## Run

```bash
python hw06-iou-augmentation/hw06_iou.py
```

Needs `data/rectangles_dsss.sec` and `data/Mini_BAGLS_dataset/` (see [data/README.md](../data/README.md)).
