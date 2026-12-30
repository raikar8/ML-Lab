"""
title: SSM S02–S03 · Discretisation and the S4D recurrence/convolution duality
week: 0
day: 3
level: hard
time: 50
tags: ssm, s4, convolution, fft, build-llm
core: no

* `discretize_zoh(A, B, delta)` — elementwise zero-order hold for diagonal A: Ā = exp(Δ·A), B̄ = (Ā − 1)/A · B.
* `ssm_kernel(A_bar, B_bar, C, T)` — for per-channel diagonal SSMs with shapes (d, N): return K of shape (d, T) with
  K[c, k] = Σ_n C[c,n]·Ā[c,n]^k·B̄[c,n].
* `ssm_recurrent(A_bar, B_bar, C, D, u)` — u: (Bt, T, d). Run h_t = Ā ⊙ h_{t−1} + B̄·u_t (state (Bt, d, N)),
  y_t = Σ_n C·h_t + D·u_t.
* `ssm_conv(K, D, u)` — y = causal convolution of u with K along time + D·u, computed with `torch.fft.rfft`/`irfft`
  using length 2T zero-padding (so it's linear, not circular).
"""

import torch

def discretize_zoh(A, B, delta):
    raise NotImplementedError  # TODO: implement


def ssm_kernel(A_bar, B_bar, C, T):
    raise NotImplementedError  # TODO: implement


def ssm_recurrent(A_bar, B_bar, C, D, u):
    raise NotImplementedError  # TODO: implement


def ssm_conv(K, D, u):
    raise NotImplementedError  # TODO: implement
