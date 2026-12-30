"""
title: Compression S07 · Magnitude, 2:4, structured and Wanda pruning
week: 0
day: 7
level: medium
time: 40
tags: pruning, sparsity, llm, build-llm
core: yes

All functions return boolean masks (True = keep) with the weight's shape unless stated.

* `magnitude_mask(w, sparsity)` — drop the `int(sparsity·numel)` smallest |w| (global over the tensor).
* `two_four_mask(w)` — in every group of 4 consecutive weights (along the last dim) keep the 2 largest |w|.
* `channel_mask(w, keep)` — a 1-D mask over output rows keeping the `keep` rows with the largest L2 norm.
* `wanda_mask(w, x, sparsity)` — score |W_ij|·‖X_:,j‖₂ (x is (n, in)); in **each row** drop the `int(sparsity·in)`
  lowest scores.
* `apply_structured(linear, keep_rows)` — return a **new, smaller** `nn.Linear` containing only the kept output rows
  (and bias entries).
"""

import torch

from torch import nn

def magnitude_mask(w, sparsity):
    raise NotImplementedError  # TODO: implement


def two_four_mask(w):
    raise NotImplementedError  # TODO: implement


def channel_mask(w, keep):
    raise NotImplementedError  # TODO: implement


def wanda_mask(w, x, sparsity):
    raise NotImplementedError  # TODO: implement


def apply_structured(linear, keep_rows):
    raise NotImplementedError  # TODO: implement
