"""
title: S08 · Sliding-window attention with a rolling cache
week: 0
day: 8
level: medium
time: 35
tags: transformer, sliding-window, kv-cache, oop, build-llm
core: no

* `RollingKVCache(KVCache)` — subclass `tiny_tf.cache.KVCache` (whose `update` appends and returns
  `(k, v, pos)`). `__init__(window)`; `update(k, v, positions)` calls the parent, then drops every cached entry with
  position < `positions[0] - window + 1` (no query in this call can see them), and returns the kept tensors.
* `SlidingWindowAttention(GroupedQueryAttention)` — subclass `tiny_tf.attention.GroupedQueryAttention`: in `__init__`
  set `self.window = cfg.window` (`ValueError` if it's None or < 1); `new_cache()` returns a `RollingKVCache(self.window)`.
  The parent's `forward` already passes `self.window` to `attention_mask`.
"""
from tiny_tf.attention import GroupedQueryAttention
from tiny_tf.cache import KVCache


class RollingKVCache(KVCache):
    def __init__(self, window: int):
        super().__init__()
        self.window = window

    def update(self, k, v, positions):
        k_all, v_all, pos_all = super().update(k, v, positions)
        keep = pos_all >= int(positions[0]) - self.window + 1
        self.k, self.v, self.pos = k_all[:, :, keep], v_all[:, :, keep], pos_all[keep]
        return self.k, self.v, self.pos


class SlidingWindowAttention(GroupedQueryAttention):
    def __init__(self, cfg, pos):
        super().__init__(cfg, pos)
        if cfg.window is None or cfg.window < 1:
            raise ValueError("sliding-window attention needs cfg.window >= 1")
        self.window = cfg.window

    def new_cache(self):
        return RollingKVCache(self.window)
