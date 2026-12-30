"""
title: SSM S05 · Mamba-2's duality: a recurrence equals masked attention with decay
week: 0
day: 5
level: hard
time: 40
tags: ssm, mamba2, linear-attention, build-llm
core: no

x: (Bt, T, P) values, a: (Bt, T) per-step decay in (0, 1], B, C: (Bt, T, N).

* `ssd_recurrent(x, a, B, C)` — state h_t (Bt, N, P): h_t = a_t·h_{t−1} + B_t x_tᵀ; y_t = C_tᵀ h_t.
* `decay_matrix(a)` — L (Bt, T, T) with L[t, s] = ∏_{r=s+1..t} a_r for s ≤ t and 0 above the diagonal. Compute it
  stably from a cumulative sum of `log a` (no Python loops).
* `ssd_quadratic(x, a, B, C)` — y = (L ∘ (C Bᵀ)) x.
"""
import torch


def ssd_recurrent(x, a, B, C):
    Bt, T, P = x.shape
    h = torch.zeros(Bt, B.shape[-1], P, dtype=x.dtype)
    ys = []
    for t in range(T):
        h = a[:, t, None, None] * h + B[:, t, :, None] * x[:, t, None, :]
        ys.append(torch.einsum("bn,bnp->bp", C[:, t], h))
    return torch.stack(ys, 1)


def decay_matrix(a):
    cum = torch.cumsum(torch.log(a), dim=1)
    L = torch.exp(cum[:, :, None] - cum[:, None, :])
    return L * torch.tril(torch.ones(a.shape[1], a.shape[1], dtype=torch.bool))


def ssd_quadratic(x, a, B, C):
    return (decay_matrix(a) * (C @ B.transpose(1, 2))) @ x
