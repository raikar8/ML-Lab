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
        if self.k is None:
            self.k, self.v, self.pos = c_kv, k_rope, positions
        else:
            self.k = torch.cat([self.k, c_kv], dim=1)
            self.v = torch.cat([self.v, k_rope], dim=1)
            self.pos = torch.cat([self.pos, positions])
        return self.k, self.v, self.pos


class MultiHeadLatentAttention(Attention):
    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        d, h, dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.n_heads, self.head_dim, self.d_c, self.d_r = h, dh, cfg.d_latent, cfg.d_rope
        self.theta = cfg.rope_theta
        self.w_dkv = nn.Linear(d, self.d_c, bias=False)
        self.kv_norm = RMSNorm(self.d_c)
        self.w_uk = nn.Linear(self.d_c, h * dh, bias=False)
        self.w_uv = nn.Linear(self.d_c, h * dh, bias=False)
        self.w_kr = nn.Linear(d, self.d_r, bias=False)
        self.w_q = nn.Linear(d, h * dh, bias=False)
        self.w_qr = nn.Linear(d, h * self.d_r, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)

    def new_cache(self):
        return LatentCache()

    def heads(self, t, width):
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, width).transpose(1, 2)

    def compress(self, x, positions):
        return self.kv_norm(self.w_dkv(x)), apply_rope(self.w_kr(x), positions, self.theta)

    def forward(self, x, positions, cache=None, absorbed=False):
        B, T, _ = x.shape
        c_kv, k_r = self.compress(x, positions)
        k_pos = positions
        if cache is not None:
            c_kv, k_r, k_pos = cache.update(c_kv, k_r, positions)
        q_c = self.heads(self.w_q(x), self.head_dim)
        q_r = apply_rope(self.heads(self.w_qr(x), self.d_r), positions, self.theta)
        if absorbed:
            w_uk = self.w_uk.weight.view(self.n_heads, self.head_dim, self.d_c)
            scores = torch.einsum("bhtc,bsc->bhts", torch.einsum("bhtd,hdc->bhtc", q_c, w_uk), c_kv)
        else:
            scores = q_c @ self.heads(self.w_uk(c_kv), self.head_dim).transpose(-2, -1)
        scores = scores + torch.einsum("bhtr,bsr->bhts", q_r, k_r)
        scores = scores / math.sqrt(self.head_dim + self.d_r)
        scores = scores.masked_fill(~attention_mask(positions, k_pos), float("-inf"))
        w = torch.softmax(scores.float(), -1).to(x.dtype)
        out = w @ self.heads(self.w_uv(c_kv), self.head_dim)
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
