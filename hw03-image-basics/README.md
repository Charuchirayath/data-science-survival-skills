# HW 3: Working with image data

**Task.** Load images, segmentation masks and metadata from the MiniBAGLS glottis segmentation dataset, show the masks overlaid on the images, and compare three ways of converting an RGB image to grayscale.

## Segmentation masks

Four random frames with an open glottis, each titled with the subject's disorder status from the `.meta` file:

![MiniBAGLS images with segmentation overlay](figures/bagls_overlays.png)

## RGB to grayscale

| Method | Formula |
|---|---|
| Lightness | (max(R, G, B) + min(R, G, B)) / 2 |
| Average | (R + G + B) / 3 |
| Luminosity | 0.21 R + 0.72 G + 0.07 B |

![Three grayscale conversion methods](figures/grayscale_methods.png)

**Which method is preferred?** The luminosity method. It weights the channels by how sensitive the human eye is to each colour (most to green, least to blue), so the result looks the most natural. In this image the red leaves stand out darker against the bright sky, while the average method flattens that contrast.

## Run

```bash
python hw03-image-basics/hw03_images.py
```

Needs `data/Mini_BAGLS_dataset/` and `data/leaves.jpg` (see [data/README.md](../data/README.md)).
