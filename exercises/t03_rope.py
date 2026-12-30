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
    raise NotImplementedError  # TODO: implement


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10_000.0) -> torch.Tensor:
    raise NotImplementedError  # TODO: implement


class RoPE(PositionalEncoding):
    def __init__(self, cfg):
        raise NotImplementedError  # TODO: implement

    def rotate(self, q, k, positions):
        raise NotImplementedError  # TODO: implement
