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
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class SwiGLU(FeedForward):
    def __init__(self, cfg, d_ff=None):
        super().__init__()
        d_ff = d_ff or cfg.ffn_dim
        self.w1 = nn.Linear(cfg.d_model, d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, attn, ffn, norm1, norm2, prenorm: bool = True):
        super().__init__()
        self.attn, self.ffn, self.norm1, self.norm2, self.prenorm = attn, ffn, norm1, norm2, prenorm

    def forward(self, x, positions, cache=None):
        if self.prenorm:
            x = x + self.attn(self.norm1(x), positions, cache)
            return x + self.ffn(self.norm2(x))
        x = self.norm1(x + self.attn(x, positions, cache))
        return self.norm2(x + self.ffn(x))
