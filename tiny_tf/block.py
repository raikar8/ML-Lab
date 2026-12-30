"""A transformer block is pure composition: any attention + any feed-forward + any norm.

post-norm (Vaswani 2017):  x = N1(x + Attn(x));     x = N2(x + FFN(x))
pre-norm  (GPT-2 onward):  x = x + Attn(N1(x));     x = x + FFN(N2(x))   — an identity path for gradients
(Xiong et al. 2020, "On Layer Normalization in the Transformer Architecture", arXiv 2002.04745)
"""
from __future__ import annotations

from torch import nn

from . import attention, ffn, norm, pos, ssm  # noqa: F401  (importing registers the implementations)
from .registry import ATTENTION, FFN, NORM


class Block(nn.Module):
    def __init__(self, attn: nn.Module, ffn: nn.Module, norm1: nn.Module, norm2: nn.Module, prenorm: bool = True):
        super().__init__()
        self.attn, self.ffn, self.norm1, self.norm2, self.prenorm = attn, ffn, norm1, norm2, prenorm

    @classmethod
    def from_config(cls, cfg, pos):
        return cls(ATTENTION.get(cfg.attention)(cfg, pos), FFN.get(cfg.ffn)(cfg),
                   NORM.get(cfg.norm)(cfg.d_model), NORM.get(cfg.norm)(cfg.d_model), cfg.prenorm)

    def forward(self, x, positions, cache=None):
        if self.prenorm:
            x = x + self.attn(self.norm1(x), positions, cache)
            return x + self.ffn(self.norm2(x))
        x = self.norm1(x + self.attn(x, positions, cache))
        return self.norm2(x + self.ffn(x))
