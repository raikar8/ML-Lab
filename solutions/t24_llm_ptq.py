"""
title: Compression S05–S06 · SmoothQuant, GPTQ and MXFP4 block quantisation
week: 0
day: 5
level: hard
time: 60
tags: quantization, llm, gptq, smoothquant, mxfp4, build-llm
core: no

* `smooth(x, w, alpha=0.5)` — per input channel j: s_j = max|X_j|^α / max|W_j|^(1−α); return `(x / s, w * s)` (w is
  (out, in), x is (n, in)). The product must be unchanged.
* `gptq(w, x, bits=4, damp=0.01)` — quantise W one input column at a time with symmetric per-row scales fixed up front
  (s = max|W_row| / (2^(b−1) − 1)), spreading each column's error onto later columns with the upper Cholesky factor U of
  H⁻¹ (H = 2XᵀX + damp·mean(diag H)·I): err = (w_j − q_j)/U_jj; W[:, j:] −= err ⊗ U[j, j:]. Return the quantised matrix.
* `mxfp4(x, block=32)` — each block shares a power-of-two scale 2^ceil(log2(max|block| / 6)); elements are rounded to
  the nearest FP4 E2M1 magnitude {0, .5, 1, 1.5, 2, 3, 4, 6} (keep the sign). Return dequantised values.
"""
import math

import torch

FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def smooth(x, w, alpha=0.5):
    s = x.abs().amax(0).clamp_min(1e-5) ** alpha / w.abs().amax(0).clamp_min(1e-5) ** (1 - alpha)
    return x / s, w * s


def gptq(w, x, bits=4, damp=0.01):
    W = w.clone().float()
    H = 2 * x.T @ x
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0])
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    qmax = 2 ** (bits - 1) - 1
    s = W.abs().amax(1).clamp_min(1e-12) / qmax
    Q = torch.zeros_like(W)
    for j in range(W.shape[1]):
        q = torch.clamp(torch.round(W[:, j] / s), -qmax - 1, qmax) * s
        Q[:, j] = q
        err = (W[:, j] - q) / U[j, j]
        W[:, j:] -= err[:, None] * U[j, j:][None, :]
    return Q


def mxfp4(x, block=32):
    flat = x.reshape(-1, block)
    amax = flat.abs().amax(1, keepdim=True).clamp_min(1e-30)
    scale = 2.0 ** torch.ceil(torch.log2(amax / 6.0))
    mag = (flat / scale).abs().clamp(max=6.0)
    q = FP4[(mag[..., None] - FP4).abs().argmin(-1)]
    return (torch.sign(flat) * q * scale).reshape(x.shape)
