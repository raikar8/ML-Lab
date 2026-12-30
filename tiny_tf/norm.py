"""Normalisation layers.

LayerNorm — Ba, Kiros & Hinton 2016, arXiv 1607.06450: y = (x − mean) / sqrt(var + eps) · γ + β over the feature dim.
RMSNorm   — Zhang & Sennrich 2019, arXiv 1910.07467: y = x / sqrt(mean(x²) + eps) · γ  (no centring, no bias).
"""
from __future__ import annotations

import torch
from torch import nn

from .registry import NORM


@NORM.register("layernorm")
class LayerNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)          # paper: population variance
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


@NORM.register("rmsnorm")
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()                                         # compute the statistic in fp32 (Llama practice)
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(dtype) * self.weight
