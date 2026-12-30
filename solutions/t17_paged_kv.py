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
        self.block_size = block_size
        self.k = torch.zeros(n_blocks, n_kv, block_size, head_dim)
        self.v = torch.zeros(n_blocks, n_kv, block_size, head_dim)
        self.refcount = [0] * n_blocks
        self.free_list = list(range(n_blocks - 1, -1, -1))

    def allocate(self):
        if not self.free_list:
            raise MemoryError("no free KV blocks")
        b = self.free_list.pop()
        self.refcount[b] = 1
        return b

    def release(self, b):
        self.refcount[b] -= 1
        if self.refcount[b] == 0:
            self.free_list.append(b)

    def used(self):
        return len(self.refcount) - len(self.free_list)


class PagedCache(KVCache):
    def __init__(self, pool: BlockPool):
        super().__init__()
        self.pool, self.table, self.n = pool, [], 0

    def __len__(self):
        return self.n

    def next_position(self):
        return 0 if self.pos is None else int(self.pos[-1]) + 1

    def fork(self):
        child = PagedCache(self.pool)
        child.table, child.n = list(self.table), self.n
        child.pos = None if self.pos is None else self.pos.clone()
        for b in self.table:
            self.pool.refcount[b] += 1
        return child

    def update(self, k, v, positions):
        bs = self.pool.block_size
        for t in range(k.shape[2]):
            slot = self.n % bs
            if slot == 0:
                self.table.append(self.pool.allocate())
            b = self.table[-1]
            if self.pool.refcount[b] > 1:
                nb = self.pool.allocate()
                self.pool.k[nb], self.pool.v[nb] = self.pool.k[b], self.pool.v[b]
                self.pool.release(b)
                self.table[-1] = b = nb
            self.pool.k[b, :, slot], self.pool.v[b, :, slot] = k[0, :, t], v[0, :, t]
            self.n += 1
        self.pos = positions if self.pos is None else torch.cat([self.pos, positions])
        k_all, v_all = self.gather()
        return k_all, v_all, self.pos

    def gather(self):
        k = torch.cat([self.pool.k[b] for b in self.table], dim=1)[:, : self.n]
        v = torch.cat([self.pool.v[b] for b in self.table], dim=1)[:, : self.n]
        return k[None], v[None]

    def free(self):
        for b in self.table:
            self.pool.release(b)
        self.table, self.n, self.pos = [], 0, None
