"""Homework 10: making Python code faster.

Task 1  Line-by-line profiling finds the bottleneck in an image-resizing function,
        which is then replaced by OpenCV.
Task 2  A CPU-bound Pi approximation is run for several N, sequentially and in parallel.
        Multiprocessing is used, because Python's GIL stops threads from running
        CPU-bound code in parallel.
Task 3  The same function compiled with Numba.
Task 4  Plot of the Pi estimates against the true value.

Timings depend on the machine; see the README for the numbers of one run.
"""
import io
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from line_profiler import LineProfiler
from numba import jit
from skimage import data
from skimage.transform import resize

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

# Values of N given in the task (97_162_66 is written exactly as in the task sheet)
NUMS = [1_822_725, 22_059_421, 32_374_695, 88_754_320, 97_162_66, 200_745_654]


# ---------------------------------------------------------------- Task 1
def res_skimage(imgs):
    new_size = (imgs[1].shape[0] // 2, imgs[1].shape[1] // 2)
    res_im = []
    for im in imgs:
        image_resized = resize(im, new_size, anti_aliasing=True)   # bottleneck
        res_im.append(image_resized)
    return np.asarray(res_im)


def res_opencv(imgs):
    new_size = (imgs[1].shape[0] // 2, imgs[1].shape[1] // 2)
    # cv2.resize expects (width, height)
    res_im = [cv2.resize(im, (new_size[1], new_size[0]), interpolation=cv2.INTER_LINEAR) for im in imgs]
    return np.asarray(res_im)


def profile(func, *args) -> tuple[str, float]:
    lp = LineProfiler(func)
    start = time.perf_counter()
    lp.runcall(func, *args)
    elapsed = time.perf_counter() - start
    stream = io.StringIO()
    lp.print_stats(stream=stream, output_unit=1e-6)
    return stream.getvalue(), elapsed


# ---------------------------------------------------------------- Task 2 and 3
def approximate_pi(n):
    """Wallis product, given in the task."""
    pi_2 = 1
    nom, den = 2.0, 1.0
    for i in range(n):
        pi_2 *= nom / den
        if i % 2:
            nom += 2
        else:
            den += 2
    return 2 * pi_2


@jit(nopython=True, fastmath=True)
def approximate_pi_numba(n):
    pi_2 = 1.0
    nom, den = 2.0, 1.0
    for i in range(n):
        pi_2 *= nom / den
        if i % 2:
            nom += 2
        else:
            den += 2
    return 2 * pi_2


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main() -> None:
    results = {}

    # Task 1: profiling
    imgs = np.uint8(data.lfw_subset() * 255)
    report_sk, t_sk = profile(res_skimage, imgs)
    report_cv, t_cv = profile(res_opencv, imgs)
    (HERE / "profile_skimage.txt").write_text(report_sk)
    (HERE / "profile_opencv.txt").write_text(report_cv)
    results["resize_seconds"] = {"skimage": round(t_sk, 4), "opencv": round(t_cv, 4),
                                 "speedup": round(t_sk / t_cv, 1)}
    print(f"Task 1: skimage {t_sk:.3f} s, OpenCV {t_cv:.3f} s ({t_sk / t_cv:.0f}x faster)")

    # Task 2: sequential vs multiprocessing
    seq, t_seq = timed(lambda: [approximate_pi(n) for n in NUMS])
    with Pool() as pool:
        par, t_par = timed(lambda: pool.map(approximate_pi, NUMS))
    assert np.allclose(seq, par)
    results["pi_seconds"] = {"sequential": round(t_seq, 2), "multiprocessing": round(t_par, 2),
                             "reduction_percent": round(100 * (1 - t_par / t_seq), 1)}
    print(f"Task 2: sequential {t_seq:.1f} s, multiprocessing {t_par:.1f} s "
          f"({100 * (1 - t_par / t_seq):.0f}% less)")

    # Task 3: Numba (compile once, then time the sequential calls)
    approximate_pi_numba(10)
    numba_res, t_numba = timed(lambda: [approximate_pi_numba(n) for n in NUMS])
    results["pi_seconds"]["numba"] = round(t_numba, 2)
    results["pi_seconds"]["numba_reduction_percent"] = round(100 * (1 - t_numba / t_seq), 1)
    print(f"Task 3: Numba {t_numba:.2f} s ({100 * (1 - t_numba / t_seq):.1f}% less than sequential)")

    # Task 4: plot of the estimates
    order = np.argsort(NUMS)
    ns = np.array(NUMS)[order]
    est = np.array(numba_res)[order]
    results["pi_estimates"] = {int(n): float(e) for n, e in zip(ns, est)}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogx(ns, est, "o", label="Approximation (Wallis product)")
    ax.axhline(math.pi, color="red", linestyle="--", label=f"True π = {math.pi:.6f}")
    ax.set_xlabel("Iterations N"); ax.set_ylabel("Estimate of π")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_title("Pi estimates against the true value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "pi_estimates.png", dpi=120)
    plt.close(fig)

    with open(HERE / "results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
