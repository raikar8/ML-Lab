"""
title: Inference S06 · Tiled attention with an online softmax
week: 0
day: 6
level: hard
time: 50
tags: inference, flashattention, online-softmax, kernels, build-llm
core: yes

* `online_softmax_update(m, l, o, s, v_block)` — one step of the online softmax for a query block: `m` (running max,
  shape (…, Tq)), `l` (running denominator), `o` (running unnormalised output (…, Tq, D)), `s` new scores (…, Tq, Tk)
  and `v_block` (…, Tk, D). Return the new `(m, l, o)`: m' = max(m, rowmax(s)); rescale l and o by exp(m − m');
  add exp(s − m')'s row sums to l and exp(s − m')·v to o.
* `flash_attention(q, k, v, block=16, causal=True)` — process query blocks and, for each, key blocks of size `block`,
  using `online_softmax_update`; skip key blocks entirely in the future; mask partially future entries with −inf;
  finish with o / l. Never build the full T×T score matrix (each score tile is at most block × block).
"""
import math

import torch


def online_softmax_update(m, l, o, s, v_block):
    m_new = torch.maximum(m, s.amax(-1))
    p = torch.exp(s - m_new[..., None])
    corr = torch.exp(m - m_new)
    return m_new, l * corr + p.sum(-1), o * corr[..., None] + p @ v_block


def flash_attention(q, k, v, block: int = 16, causal: bool = True):
    T, D = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    for qs in range(0, T, block):
        qb = q[..., qs:qs + block, :] * scale
        q_idx = torch.arange(qs, min(qs + block, T))
        m = torch.full(qb.shape[:-1], float("-inf"))
        l = torch.zeros(qb.shape[:-1])
        o = torch.zeros_like(qb)
        for ks in range(0, T, block):
            if causal and ks > q_idx[-1]:
                break
            s = qb @ k[..., ks:ks + block, :].transpose(-2, -1)
            if causal:
                k_idx = torch.arange(ks, min(ks + block, T))
                s = s.masked_fill(k_idx[None, :] > q_idx[:, None], float("-inf"))
            m, l, o = online_softmax_update(m, l, o, s, v[..., ks:ks + block, :])
        out[..., qs:qs + block, :] = o / l[..., None]
    return out
