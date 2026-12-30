"""Caches for autoregressive decoding (one object per attention layer).

Keys are cached *after* RoPE, together with their absolute positions, so masks stay correct for any mix of
prefill and decode steps.
"""
from __future__ import annotations

import torch


class KVCache:
    """Grows by T entries per call: stores k, v of shape (B, H_kv, T_total, D) plus positions (T_total,)."""

    def __init__(self):
        self.k = self.v = self.pos = None

    def __len__(self) -> int:
        return 0 if self.pos is None else self.pos.numel()

    def next_position(self) -> int:
        return 0 if self.pos is None else int(self.pos[-1]) + 1

    def update(self, k, v, positions):
        if self.k is None:
            self.k, self.v, self.pos = k, v, positions
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
            self.pos = torch.cat([self.pos, positions])
        return self.k, self.v, self.pos

    def nbytes(self) -> int:
        return 0 if self.k is None else self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()


class RollingKVCache(KVCache):
    """Sliding-window attention only ever looks back `window` tokens, so older entries can be dropped:
    memory stays O(window) instead of O(T) (Mistral 7B, arXiv 2310.06825; Gemma 2/3 local layers)."""

    def __init__(self, window: int):
        super().__init__()
        self.window = window

    def update(self, k, v, positions):
        k_all, v_all, pos_all = super().update(k, v, positions)
        # keep enough history for the *oldest* new query: it may attend back window-1 positions
        keep_from = int(positions[0]) - self.window + 1
        keep = pos_all >= keep_from
        if not bool(keep.all()):
            self.k, self.v, self.pos = k_all[:, :, keep], v_all[:, :, keep], pos_all[keep]
        return self.k, self.v, self.pos

    def next_position(self) -> int:
        return 0 if self.pos is None else int(self.pos[-1]) + 1


class LatentCache(KVCache):
    """MLA caches the compressed latent c_KV (d_c per token) and one shared RoPE key (d_R per token) instead of
    full per-head K and V (DeepSeek-V2, arXiv 2405.04434 §2.1)."""

    def update(self, c_kv, k_rope, positions):          # shapes (B, T, d_c) and (B, T, d_R)
        if self.k is None:
            self.k, self.v, self.pos = c_kv, k_rope, positions
        else:
            self.k = torch.cat([self.k, c_kv], dim=1)
            self.v = torch.cat([self.v, k_rope], dim=1)
            self.pos = torch.cat([self.pos, positions])
        return self.k, self.v, self.pos
