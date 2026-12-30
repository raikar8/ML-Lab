"""
title: SSM S04 · Mamba's selective scan
week: 0
day: 4
level: hard
time: 45
tags: ssm, mamba, selective-scan, build-llm
core: yes

* `selective_scan(x, delta, A, B, C, D, h0=None)` — Mamba's S6 recurrence. Shapes: x, delta (Bt, T, d); A (d, N);
  B, C (Bt, T, N); D (d,). With state h (Bt, d, N):
  h_t = exp(Δ_t·A) ⊙ h_{t−1} + (Δ_t·x_t)·B_t   and   y_t = Σ_n C_t·h_t + D·x_t. Return `(y, h_last)`.
* `streaming(x, delta, A, B, C, D, chunk)` — process the sequence in chunks of length `chunk`, carrying the state
  between calls; must equal the one-shot result (that's what a streaming audio model does).
"""

import torch

def selective_scan(x, delta, A, B, C, D, h0=None):
    raise NotImplementedError  # TODO: implement


def streaming(x, delta, A, B, C, D, chunk: int):
    raise NotImplementedError  # TODO: implement
