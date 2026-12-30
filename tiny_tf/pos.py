"""Positional encodings.

Two families with one interface:
* absolute encodings are **added to the token embeddings** (`embed`), e.g. sinusoidal (Vaswani et al. 2017,
  arXiv 1706.03762 §3.5) and learned (GPT-2);
* relative encodings act on q and k inside attention (`rotate`), e.g. RoPE (Su et al. 2021, "RoFormer",
  arXiv 2104.09864): rotate each 2-D pair (q_{2i}, q_{2i+1}) by angle m·θ_i with θ_i = base^(−2i/d), so that
  ⟨R_m q, R_n k⟩ depends only on m − n.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .registry import POS


class PositionalEncoding(nn.Module):
    """Base class: both hooks default to 'do nothing'."""

    def embed(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return x

    def rotate(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        return q, k


@POS.register("none")
class NoPE(PositionalEncoding):
    def __init__(self, cfg=None):
        super().__init__()


@POS.register("sinusoidal")
class Sinusoidal(PositionalEncoding):
    def __init__(self, cfg):
        super().__init__()
        d, n = cfg.d_model, cfg.max_seq_len
        pos = torch.arange(n).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10_000.0) / d))   # 1 / 10000^(2i/d)
        pe = torch.zeros(n, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def embed(self, x, positions):
        return x + self.pe[positions]


@POS.register("learned")
class Learned(PositionalEncoding):
    def __init__(self, cfg):
        super().__init__()
        self.table = nn.Embedding(cfg.max_seq_len, cfg.d_model)

    def embed(self, x, positions):
        return x + self.table(positions)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) → (−x2, x1) on the two halves of the last dim — the 'GPT-NeoX / Llama' RoPE layout.

    Note: RoFormer's paper pairs *adjacent* dims (2i, 2i+1); HF Llama pairs dim i with i + d/2. Both are valid
    rotations, but weights trained with one layout do not work with the other (a classic porting bug).
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_angles(dim: int, positions: torch.Tensor, theta: float = 10_000.0):
    inv_freq = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)        # θ_i, shape (dim/2,)
    ang = positions.float()[:, None] * inv_freq[None, :]                               # m·θ_i, shape (T, dim/2)
    ang = torch.cat((ang, ang), dim=-1)                                                # match rotate_half layout
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10_000.0) -> torch.Tensor:
    """x: (..., T, dim). Returns x rotated by its position: x·cos + rotate_half(x)·sin."""
    cos, sin = rope_angles(x.shape[-1], positions, theta)
    return (x.float() * cos + rotate_half(x.float()) * sin).to(x.dtype)


@POS.register("rope")
class RoPE(PositionalEncoding):
    def __init__(self, cfg):
        super().__init__()
        self.theta = cfg.rope_theta

    def rotate(self, q, k, positions):
        return apply_rope(q, positions, self.theta), apply_rope(k, positions, self.theta)
