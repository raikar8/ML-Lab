"""
title: Compression S02 · Affine quantisation, granularity and calibration
week: 0
day: 2
level: medium
time: 45
tags: quantization, calibration, build-llm
core: yes

* `quant_params(x, bits=8, symmetric=True)` — per-tensor scale and zero-point (both 0-d tensors). Symmetric:
  s = max|x| / (2^(b−1) − 1), z = 0. Asymmetric (unsigned codes 0…2^b − 1): extend the range to include 0, s = (max − min)/(2^b − 1),
  z = round(−min/s).
* `quantize(x, s, z, bits, symmetric)` → clamped integer codes (as float tensors); `dequantize(q, s, z)` → s·(q − z).
* `per_channel_fake_quant(w, bits)` — symmetric, one scale per **row** (dim 0); return the dequantised tensor.
* `per_group_fake_quant(w, bits, group)` — symmetric, one scale per `group` consecutive values within each row.
* `best_clip(x, bits, grid=50)` — the clipping threshold c in linspace(0.1·max|x|, max|x|, grid) minimising the MSE of
  symmetric quantisation with range [−c, c] (values beyond ±c are clipped).
"""

import torch

def quant_params(x, bits=8, symmetric=True):
    raise NotImplementedError  # TODO: implement


def quantize(x, s, z, bits=8, symmetric=True):
    raise NotImplementedError  # TODO: implement


def dequantize(q, s, z):
    raise NotImplementedError  # TODO: implement


def per_channel_fake_quant(w, bits):
    raise NotImplementedError  # TODO: implement


def per_group_fake_quant(w, bits, group):
    raise NotImplementedError  # TODO: implement


def best_clip(x, bits, grid=50):
    raise NotImplementedError  # TODO: implement
