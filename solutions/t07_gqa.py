"""
title: S07 · Grouped-query attention by overriding one method
week: 0
day: 7
level: easy
time: 25
tags: transformer, gqa, mqa, oop, kv-cache, build-llm
core: yes

Reuse by inheritance: `tiny_tf.attention.MultiHeadAttention` already sizes `wk`/`wv` by `self.kv_heads()` and repeats
K/V heads with `expand_kv`. Write:

* `GroupedQueryAttention(MultiHeadAttention)` — override **only** `kv_heads()` to return `self.cfg.kv_heads`.
* `kv_bytes_per_token(cfg, bytes_per_value=2)` — cache bytes per token for the whole model:
  2 (K and V) × n_layers × kv_heads × head_dim × bytes_per_value.
* `mean_pool_kv(weight, n_heads, n_kv)` — convert an MHA K (or V) projection weight of shape (n_heads·dh, d) to GQA:
  average the heads within each group, returning (n_kv·dh, d) (the GQA paper's checkpoint conversion).
"""
import torch

from tiny_tf.attention import MultiHeadAttention


class GroupedQueryAttention(MultiHeadAttention):
    def kv_heads(self) -> int:
        return self.cfg.kv_heads


def kv_bytes_per_token(cfg, bytes_per_value: float = 2.0) -> float:
    return 2 * cfg.n_layers * cfg.kv_heads * cfg.head_dim * bytes_per_value


def mean_pool_kv(weight: torch.Tensor, n_heads: int, n_kv: int) -> torch.Tensor:
    dh = weight.shape[0] // n_heads
    w = weight.view(n_kv, n_heads // n_kv, dh, weight.shape[1])
    return w.mean(1).reshape(n_kv * dh, weight.shape[1])
