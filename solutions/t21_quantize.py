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
    if symmetric:
        s = x.abs().max().clamp_min(1e-12) / (2 ** (bits - 1) - 1)
        return s, torch.zeros(())
    lo, hi = torch.minimum(x.min(), torch.zeros(())), torch.maximum(x.max(), torch.zeros(()))
    s = (hi - lo).clamp_min(1e-12) / (2 ** bits - 1)
    return s, torch.round(-lo / s)


def quantize(x, s, z, bits=8, symmetric=True):
    lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if symmetric else (0, 2 ** bits - 1)
    return torch.clamp(torch.round(x / s) + z, lo, hi)


def dequantize(q, s, z):
    return s * (q - z)


def per_channel_fake_quant(w, bits):
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
    return torch.clamp(torch.round(w / s), -qmax - 1, qmax) * s


def per_group_fake_quant(w, bits, group):
    rows, cols = w.shape
    return per_channel_fake_quant(w.reshape(-1, group), bits).reshape(rows, cols)


def best_clip(x, bits, grid=50):
    qmax = 2 ** (bits - 1) - 1
    m = x.abs().max().item()
    best, best_c = float("inf"), m
    for c in torch.linspace(0.1 * m, m, grid).tolist():
        s = c / qmax
        err = (torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s - x).pow(2).mean().item()
        if err < best:
            best, best_c = err, c
    return best_c
