"""
title: S06 · A KV cache and a generate loop
week: 0
day: 6
level: medium
time: 40
tags: transformer, kv-cache, inference, build-llm
core: yes

* `KVCache` — starts empty (`k = v = pos = None`). `update(k, v, positions)` appends along the time dimension
  (dim 2 for k, v of shape (B, H, T, D); dim 0 for positions) and returns `(k_all, v_all, pos_all)`. `__len__` → number
  of cached tokens; `next_position()` → 0 if empty, else last position + 1.
* `generate(model, idx, max_new_tokens, use_cache=True)` — greedy decoding with a model that accepts
  `model(idx, cache)` and has `model.blocks[i].attn` layers: with the cache, run the prompt once, then feed **only the
  new token** each step; without it, re-run the whole sequence each step. Return the prompt plus new tokens.
"""

import torch

class KVCache:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def __len__(self):
        raise NotImplementedError  # TODO: implement

    def next_position(self):
        raise NotImplementedError  # TODO: implement

    def update(self, k, v, positions):
        raise NotImplementedError  # TODO: implement


@torch.no_grad()
def generate(model, idx, max_new_tokens: int, use_cache: bool = True):
    raise NotImplementedError  # TODO: implement
