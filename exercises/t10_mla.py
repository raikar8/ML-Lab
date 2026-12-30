"""
title: S10 · Multi-head latent attention with the absorbed decode path
week: 0
day: 10
level: hard
time: 60
tags: transformer, mla, deepseek, kv-cache, build-llm
core: no

Implement DeepSeek-V2's MLA as a subclass of `tiny_tf.attention.Attention` (exact names, so reference weights load):
`w_dkv` (d → d_c), `kv_norm` (`RMSNorm(d_c)` from `tiny_tf.norm`), `w_uk`, `w_uv` (d_c → h·dh), `w_kr` (d → d_R),
`w_q` (d → h·dh), `w_qr` (d → h·d_R), `wo` (h·dh → d), all bias-free; d_c = `cfg.d_latent`, d_R = `cfg.d_rope`.

* `LatentCache(KVCache)` — `update(c_kv, k_rope, positions)` appends along dim 1 (shapes (B, T, d_c) and (B, T, d_R))
  and returns `(c_all, kr_all, pos_all)`.
* `new_cache()` → `LatentCache()`. `compress(x, positions)` → `(kv_norm(w_dkv(x)), apply_rope(w_kr(x), positions))`.
* `forward(x, positions, cache=None, absorbed=False)`: compress (and update the cache); q_c = heads of `w_q(x)`,
  q_r = RoPE(heads of `w_qr(x)`); scores = q_c·k_cᵀ + q_r·k_rᵀ (k_r is shared by all heads), scaled by
  1/sqrt(dh + d_R), causal mask, softmax, times v = heads of `w_uv(c_kv)`, merge, `wo`. With `absorbed=True`, never
  build k_c: compute `q_lat = einsum(q_c, W_UK per head)` and score against `c_kv` directly.
"""

import math

import torch

from torch import nn

from tiny_tf.attention import Attention, attention_mask

from tiny_tf.cache import KVCache

from tiny_tf.norm import RMSNorm

from tiny_tf.pos import apply_rope

class LatentCache(KVCache):
    def update(self, c_kv, k_rope, positions):
        raise NotImplementedError  # TODO: implement


class MultiHeadLatentAttention(Attention):
    def __init__(self, cfg, pos):
        raise NotImplementedError  # TODO: implement

    def new_cache(self):
        raise NotImplementedError  # TODO: implement

    def heads(self, t, width):
        raise NotImplementedError  # TODO: implement

    def compress(self, x, positions):
        raise NotImplementedError  # TODO: implement

    def forward(self, x, positions, cache=None, absorbed=False):
        raise NotImplementedError  # TODO: implement
