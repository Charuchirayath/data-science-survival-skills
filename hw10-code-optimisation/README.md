# HW 10: Making Python code faster

**Task.** Find a bottleneck with line-by-line profiling, parallelise a CPU-bound function, and speed up the function itself with Numba.

| Step | Before | After | Change |
|---|---|---|---|
| 1. Resize 200 images: scikit-image → OpenCV | 36 ms | 3 ms | 12× faster |
| 2. Pi approximation for 6 values of N: sequential → multiprocessing | 18.1 s | 12.0 s | 34% less time |
| 3. Same function compiled with Numba (sequential) | 18.1 s | 1.6 s | 91% less time |

Timings are from one run on a two-core machine; they vary between machines.

## 1. Profiling

`line_profiler` shows that one line takes 99% of the run time:

```
Line      Hits   Time (µs)  % Time  Line Contents
  41       200     35426.0    99.2      image_resized = resize(im, new_size, anti_aliasing=True)
```

Replacing scikit-image's `resize` with OpenCV's `cv2.resize`, which is implemented in optimised C++, removes the bottleneck. The full profiles are in [`profile_skimage.txt`](profile_skimage.txt) and [`profile_opencv.txt`](profile_opencv.txt).

## 2. Multiprocessing, not multithreading

The Pi approximation is pure Python arithmetic, so it is CPU-bound. Python's global interpreter lock (GIL) lets only one thread run Python code at a time, so threads would not run it in parallel. Separate processes each have their own interpreter and can use all CPU cores.

The gain is limited here because the largest N (about 200 million iterations) is almost half of the total work. One call cannot be split across processes, so the parallel run can never be faster than that single call.

## 3. Numba

```python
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
```

Numba compiles the loop to machine code, which makes every call about 11× faster. At that speed, starting extra processes costs more than it saves, so the sequential Numba version is the fastest option overall.

## 4. Results

![Pi estimates against the true value](figures/pi_estimates.png)

All estimates agree with π to about six decimal places. Beyond roughly 10 million iterations, the remaining scatter comes from floating-point rounding in the long product, not from too few iterations.

## Run

```bash
python hw10-code-optimisation/hw10_optimisation.py
```

The face images come with scikit-image; no download is needed.
