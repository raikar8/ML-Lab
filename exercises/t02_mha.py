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
        raise NotImplementedError  # TODO: implement

    def __init__(self, cfg, pos):
        raise NotImplementedError  # TODO: implement

    def split(self, t, heads):
        raise NotImplementedError  # TODO: implement

    def expand_kv(self, t):
        raise NotImplementedError  # TODO: implement

    def forward(self, x, positions, cache=None):
        raise NotImplementedError  # TODO: implement
