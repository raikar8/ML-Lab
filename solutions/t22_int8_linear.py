"""
title: Compression S03 · An integer-only linear layer with fixed-point requantisation
week: 0
day: 3
level: hard
time: 50
tags: quantization, int8, embedded, fixed-point, build-llm
core: yes

* `quantize_multiplier(real)` — for 0 < real < 1 return `(m0, shift)` with m0 an integer in [2³⁰, 2³¹) and
  real ≈ m0 · 2^(−shift) (normalise real into [0.5, 1), then m0 = round(real·2³¹)).
* `requantize(acc, m0, shift, zero=0)` — int32 accumulators → int8: ((acc·m0 + 2^(shift−1)) >> shift) + zero, clamped to
  [−128, 127]; do the product in int64.
* `int8_linear(x_q, w_q, b_q, x_s, w_s, y_s)` — symmetric int8 inputs and weights, int32 bias `b_q` (scale x_s·w_s) or None:
  accumulate x_q·w_qᵀ (+ b_q) in int32, then requantise with the multiplier x_s·w_s / y_s. No float matmul allowed on the
  integer path.
* `quantize_bias(b, x_s, w_s)` — round(b / (x_s·w_s)) as int32.
"""
import torch


def quantize_multiplier(real: float):
    shift = 0
    while real < 0.5:
        real *= 2
        shift += 1
    m0 = int(round(real * (1 << 31)))
    if m0 == (1 << 31):
        m0 //= 2
        shift -= 1
    return m0, shift + 31


def requantize(acc, m0, shift, zero=0):
    prod = acc.to(torch.int64) * m0
    out = ((prod + (1 << (shift - 1))) >> shift) + zero
    return torch.clamp(out, -128, 127).to(torch.int32)


def int8_linear(x_q, w_q, b_q, x_s, w_s, y_s):
    acc = x_q.to(torch.int32) @ w_q.to(torch.int32).T
    if b_q is not None:
        acc = acc + b_q
    m0, shift = quantize_multiplier(float(x_s * w_s / y_s))
    return requantize(acc, m0, shift)


def quantize_bias(b, x_s, w_s):
    return torch.round(b / (x_s * w_s)).to(torch.int32)
