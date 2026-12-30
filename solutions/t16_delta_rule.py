"""
title: SSM S06 · Linear attention, the delta rule, Gated DeltaNet and KDA
week: 0
day: 6
level: hard
time: 50
tags: linear-attention, deltanet, gated-deltanet, kimi, build-llm
core: yes

q, k: (Bt, T, dk) (k L2-normalised), v: (Bt, T, dv). The memory S is (Bt, dk, dv), output o_t = S_tᵀ q_t.

* `run_memory(q, k, v, beta=None, decay=None)` — the shared loop (write it once, reuse it four times): at each step
  optionally apply `decay(S, t)`, then the additive update (beta None) or the delta update; collect o_t.
* `linear_attention(q, k, v)` — S_t = S_{t−1} + k_t v_tᵀ.
* `delta_rule(q, k, v, beta)` — read v_old = S_{t−1}ᵀ k_t, then S_t = S_{t−1} + β_t k_t (v_t − v_old)ᵀ.
* `gated_delta_rule(q, k, v, beta, alpha)` — first decay the whole state by the scalar α_t, then the delta update.
* `kda(q, k, v, beta, alpha_channels)` — Kimi Delta Attention: decay row i of S (key channel i) by α_t[i]
  (alpha_channels: (Bt, T, dk)), then the delta update.
"""
import torch


def run_memory(q, k, v, beta=None, decay=None):
    """Shared loop: optional decay of S, then an additive (beta=None) or delta-rule update."""
    Bt, T, dk = k.shape
    S = torch.zeros(Bt, dk, v.shape[-1], dtype=q.dtype)
    out = []
    for t in range(T):
        if decay is not None:
            S = decay(S, t)
        kt, vt = k[:, t], v[:, t]
        if beta is None:
            S = S + kt[:, :, None] * vt[:, None, :]
        else:
            v_old = torch.einsum("bk,bkv->bv", kt, S)
            S = S + beta[:, t, None, None] * kt[:, :, None] * (vt - v_old)[:, None, :]
        out.append(torch.einsum("bk,bkv->bv", q[:, t], S))
    return torch.stack(out, 1)


def linear_attention(q, k, v):
    return run_memory(q, k, v)


def delta_rule(q, k, v, beta):
    return run_memory(q, k, v, beta)


def gated_delta_rule(q, k, v, beta, alpha):
    return run_memory(q, k, v, beta, lambda S, t: alpha[:, t, None, None] * S)


def kda(q, k, v, beta, alpha_channels):
    return run_memory(q, k, v, beta, lambda S, t: alpha_channels[:, t, :, None] * S)
