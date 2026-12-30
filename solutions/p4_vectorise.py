"""
title: Performance — from Python loops to vectorised NumPy
week: 0
day: 5
level: medium
time: 40
tags: python, numpy, performance, vectorisation, course
core: yes

Each function has a slow pure-Python reference in the tests. Yours must give the same results **without Python
loops over samples** (no `for`/`while` inside these functions, no comprehensions over the data) and be at least 10×
faster on the test sizes.

* `frame_energy(x, frame, hop)` — `x` is a 1-D float array; return a 1-D array with the mean of squares of each full
  frame `x[i*hop : i*hop+frame]`. Hint: `np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]`.
* `moving_average(x, k)` — mean of each length-k window (length `len(x) - k + 1`); use a cumulative sum.
* `pairwise_sq_dists(a, b)` — `a` is (n, d), `b` is (m, d); return the (n, m) matrix of squared Euclidean distances
  using `‖a‖² + ‖b‖² − 2 a·bᵀ` (broadcasting); clip tiny negative values to 0.
* `normalise_rows(m)` — divide each row by its L2 norm; rows that are all zero stay zero.
"""
import numpy as np


def frame_energy(x, frame: int, hop: int):
    x = np.asarray(x, dtype=float)
    if len(x) < frame:
        return np.zeros(0)
    windows = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    return np.mean(windows ** 2, axis=1)


def moving_average(x, k: int):
    x = np.asarray(x, dtype=float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    return (c[k:] - c[:-k]) / k


def pairwise_sq_dists(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.maximum(d, 0.0)


def normalise_rows(m):
    m = np.asarray(m, dtype=float)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, n, out=np.zeros_like(m), where=n > 0)
