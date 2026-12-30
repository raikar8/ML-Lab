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
        self.k = self.v = self.pos = None

    def __len__(self):
        return 0 if self.pos is None else self.pos.numel()

    def next_position(self):
        return 0 if self.pos is None else int(self.pos[-1]) + 1

    def update(self, k, v, positions):
        if self.k is None:
            self.k, self.v, self.pos = k, v, positions
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
            self.pos = torch.cat([self.pos, positions])
        return self.k, self.v, self.pos


@torch.no_grad()
def generate(model, idx, max_new_tokens: int, use_cache: bool = True):
    cache = [KVCache() for _ in model.blocks] if use_cache else None
    logits = model(idx, cache)[:, -1]
    out = idx
    for _ in range(max_new_tokens):
        nxt = logits.argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        logits = (model(nxt, cache) if use_cache else model(out))[:, -1]
    return out
