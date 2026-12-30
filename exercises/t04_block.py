"""
title: S04 · RMSNorm, SwiGLU and the pre-norm block
week: 0
day: 4
level: medium
time: 40
tags: transformer, normalization, swiglu, oop, build-llm
core: yes

* `RMSNorm(d, eps=1e-6)` — parameter `weight` (ones); y = x / sqrt(mean(x², last dim) + eps) · weight (compute the
  statistic in float32).
* `SwiGLU(FeedForward)` — `__init__(cfg, d_ff=None)` (default `cfg.ffn_dim`) with **bias-free** linears `w1` (gate),
  `w3` (value): d → d_ff and `w2`: d_ff → d; forward = w2(silu(w1 x) · w3 x).
* `Block(attn, ffn, norm1, norm2, prenorm=True)` — composition: store the four modules; pre-norm forward is
  x + attn(norm1(x), positions, cache) then x + ffn(norm2(x)); post-norm is norm1(x + attn(x, …)) then
  norm2(x + ffn(x)).
"""

import torch

import torch.nn.functional as F

from torch import nn

from tiny_tf.ffn import FeedForward

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


class SwiGLU(FeedForward):
    def __init__(self, cfg, d_ff=None):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


class Block(nn.Module):
    def __init__(self, attn, ffn, norm1, norm2, prenorm: bool = True):
        raise NotImplementedError  # TODO: implement

    def forward(self, x, positions, cache=None):
        raise NotImplementedError  # TODO: implement
