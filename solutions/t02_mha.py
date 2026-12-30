"""
title: S02 · Multi-head attention as a class
week: 0
day: 2
level: medium
time: 40
tags: transformer, attention, oop, build-llm, pytorch
core: yes

Implement `MultiHeadAttention`, a subclass of `tiny_tf.attention.Attention` (whose `__init__(cfg, pos)` stores
`self.cfg` and `self.pos`). Use these **exact attribute names** — the tests load the reference weights into your class:

* `wq`: `nn.Linear(d, h·dh, bias=False)`; `wk`, `wv`: `nn.Linear(d, n_kv·dh, bias=False)`; `wo`: `nn.Linear(h·dh, d, bias=False)`,
  where d = `cfg.d_model`, h = `cfg.n_heads`, dh = `cfg.head_dim`, and n_kv = `self.kv_heads()`.
* `kv_heads()` returns `cfg.n_heads` (subclasses will override this one method).
* `split(t, heads)`: (B, T, heads·dh) → (B, heads, T, dh). `expand_kv(t)`: repeat each KV head n_heads // n_kv times
  along dim 1 (`repeat_interleave`).
* `forward(x, positions, cache=None)`: project, split, apply `self.pos.rotate(q, k, positions)`, update the cache if
  given (`k, v, k_pos = cache.update(k, v, positions)`), mask with `attention_mask(positions, k_pos)`, run `sdpa`,
  merge heads, apply `wo`. You may import `sdpa` and `attention_mask` from `tiny_tf.attention` (or use yours from t01).
"""
import torch
from torch import nn

from tiny_tf.attention import Attention, attention_mask, sdpa


class MultiHeadAttention(Attention):
    def kv_heads(self) -> int:
        return self.cfg.n_heads

    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        d, h, dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.n_heads, self.head_dim, self.n_kv = h, dh, self.kv_heads()
        self.wq = nn.Linear(d, h * dh, bias=False)
        self.wk = nn.Linear(d, self.n_kv * dh, bias=False)
        self.wv = nn.Linear(d, self.n_kv * dh, bias=False)
        self.wo = nn.Linear(h * dh, d, bias=False)

    def split(self, t, heads):
        B, T, _ = t.shape
        return t.view(B, T, heads, self.head_dim).transpose(1, 2)

    def expand_kv(self, t):
        rep = self.n_heads // self.n_kv
        return t if rep == 1 else t.repeat_interleave(rep, dim=1)

    def forward(self, x, positions, cache=None):
        B, T, _ = x.shape
        q = self.split(self.wq(x), self.n_heads)
        k = self.split(self.wk(x), self.n_kv)
        v = self.split(self.wv(x), self.n_kv)
        q, k = self.pos.rotate(q, k, positions)
        k_pos = positions
        if cache is not None:
            k, v, k_pos = cache.update(k, v, positions)
        out = sdpa(q, self.expand_kv(k), self.expand_kv(v), attention_mask(positions, k_pos))
        return self.wo(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))
