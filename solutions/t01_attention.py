"""
title: S01 · Scaled dot-product attention and the causal mask
week: 0
day: 1
level: easy
time: 25
tags: transformer, attention, build-llm, pytorch
core: yes

Write the two functions every transformer interview starts with. Shapes: q (B, H, Tq, D), k and v (B, H, Tk, D).

* `attention_mask(q_pos, k_pos, window=None)` — a boolean (Tq, Tk) tensor, True where query i may attend key j:
  `k_pos[j] <= q_pos[i]`, and if `window` is given also `q_pos[i] - k_pos[j] < window`. Use broadcasting, no loops.
* `sdpa(q, k, v, allowed=None, scale=None)` — softmax(q·kᵀ · scale, masked with −inf where not allowed) · v, with
  `scale = 1/sqrt(D)` by default. Compute the softmax in float32 and cast back. Don't call
  `F.scaled_dot_product_attention` (the tests compare against it).
"""
import math

import torch


def attention_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: int | None = None) -> torch.Tensor:
    allowed = k_pos[None, :] <= q_pos[:, None]
    if window is not None:
        allowed &= (q_pos[:, None] - k_pos[None, :]) < window
    return allowed


def sdpa(q, k, v, allowed=None, scale=None):
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * scale
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v
