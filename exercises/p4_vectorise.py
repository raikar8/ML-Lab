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
    raise NotImplementedError  # TODO: implement


def moving_average(x, k: int):
    raise NotImplementedError  # TODO: implement


def pairwise_sq_dists(a, b):
    raise NotImplementedError  # TODO: implement


def normalise_rows(m):
    raise NotImplementedError  # TODO: implement
