"""
title: Inference S02 · A paged KV cache with prefix sharing
week: 0
day: 2
level: hard
time: 60
tags: inference, kv-cache, paged-attention, systems, build-llm
core: yes

Implement the memory manager of a serving engine.

* `BlockPool(n_blocks, block_size, n_kv, head_dim)` — tensors `k`, `v` of shape (n_blocks, n_kv, block_size, head_dim),
  a `refcount` list and a free list. `allocate()` → a block id with refcount 1 (`MemoryError` when empty);
  `release(b)` decrements and returns the block to the free list at 0; `used()` → blocks in use.
* `PagedCache(KVCache)` — subclass `tiny_tf.cache.KVCache` for one layer, batch size 1, with a block `table` and a
  token count `n`:
  - `update(k, v, positions)` (k, v: (1, n_kv, T, D)) writes token by token, allocating a new block whenever the
    last one is full; if the last block is **shared** (refcount > 1) copy it into a new block first
    (**copy-on-write**). Returns `(k_all, v_all, pos_all)` read back in order with `gather()`.
  - `fork()` → a new `PagedCache` sharing all blocks (refcounts + 1, no copying); `free()` releases every block.
  - `__len__` → `n`; `next_position()` → last position + 1 (0 when empty).
"""

import torch

from tiny_tf.cache import KVCache

class BlockPool:
    def __init__(self, n_blocks, block_size, n_kv, head_dim):
        raise NotImplementedError  # TODO: implement

    def allocate(self):
        raise NotImplementedError  # TODO: implement

    def release(self, b):
        raise NotImplementedError  # TODO: implement

    def used(self):
        raise NotImplementedError  # TODO: implement


class PagedCache(KVCache):
    def __init__(self, pool: BlockPool):
        raise NotImplementedError  # TODO: implement

    def __len__(self):
        raise NotImplementedError  # TODO: implement

    def next_position(self):
        raise NotImplementedError  # TODO: implement

    def fork(self):
        raise NotImplementedError  # TODO: implement

    def update(self, k, v, positions):
        raise NotImplementedError  # TODO: implement

    def gather(self):
        raise NotImplementedError  # TODO: implement

    def free(self):
        raise NotImplementedError  # TODO: implement
