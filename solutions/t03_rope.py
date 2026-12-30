"""
title: S03 · Rotary position embeddings (RoPE)
week: 0
day: 3
level: medium
time: 35
tags: transformer, rope, positional-encoding, build-llm
core: yes

* `rotate_half(x)` — split the last dimension into halves (x1, x2) and return cat(−x2, x1).
* `apply_rope(x, positions, theta=10000.0)` — x has shape (..., T, dim). With θ_i = theta^(−2i/dim) for
  i = 0…dim/2−1, angles = positions[:, None] · θ (shape (T, dim/2)), duplicated to (T, dim) by concatenating with
  itself; return `x·cos(angles) + rotate_half(x)·sin(angles)` (computed in float32, cast back to x's dtype).
* `RoPE(PositionalEncoding)` — `__init__(self, cfg)` stores `cfg.rope_theta`; `rotate(q, k, positions)` applies
  `apply_rope` to both and returns them.
"""
import torch

from tiny_tf.pos import PositionalEncoding


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10_000.0) -> torch.Tensor:
    dim = x.shape[-1]
    inv_freq = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    ang = positions.float()[:, None] * inv_freq[None, :]
    ang = torch.cat((ang, ang), dim=-1)
    return (x.float() * ang.cos() + rotate_half(x.float()) * ang.sin()).to(x.dtype)


class RoPE(PositionalEncoding):
    def __init__(self, cfg):
        super().__init__()
        self.theta = cfg.rope_theta

    def rotate(self, q, k, positions):
        return apply_rope(q, positions, self.theta), apply_rope(k, positions, self.theta)
