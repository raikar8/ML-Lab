"""
title: SSM S01 · Linear recurrence and the parallel scan
week: 0
day: 1
level: medium
time: 35
tags: ssm, scan, recurrence, build-llm
core: yes

* `linear_recurrence(a, b, h0=None)` — tensors with time on dim 1; return all h_t for h_t = a_t·h_{t−1} + b_t
  (h_{−1} = `h0` or zeros).
* `combine(left, right)` — the associative operator on pairs: `(a1, b1)` then `(a2, b2)` → `(a1·a2, a2·b1 + b2)`.
* `parallel_scan(a, b)` — the same outputs in ⌈log₂T⌉ rounds (Hillis–Steele): at round r every position t ≥ 2^r combines
  with the running pair at t − 2^r. **No Python loop over time steps** (loop over rounds only).
"""
import torch


def linear_recurrence(a, b, h0=None):
    h = torch.zeros_like(b[:, 0]) if h0 is None else h0
    out = []
    for t in range(b.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, dim=1)


def combine(left, right):
    a1, b1 = left
    a2, b2 = right
    return a1 * a2, a2 * b1 + b2


def parallel_scan(a, b):
    a, b = a.clone(), b.clone()
    T, step = b.shape[1], 1
    while step < T:
        a_prev, b_prev = torch.ones_like(a), torch.zeros_like(b)
        a_prev[:, step:], b_prev[:, step:] = a[:, :-step], b[:, :-step]
        a, b = combine((a_prev, b_prev), (a, b))
        step *= 2
    return b
