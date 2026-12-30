"""
title: Compression S10–S11 · LoRA, NF4 quantisation and DoRA from scratch
week: 0
day: 10
level: hard
time: 60
tags: lora, qlora, dora, peft, fine-tuning, build-llm
core: yes

* `LoRALinear(base, r=8, alpha=16)` — wraps an `nn.Linear`: freeze its parameters; trainable `A` (r × in, Kaiming-uniform
  with a=√5) and `B` (out × r, zeros); `scaling = alpha / r`; `forward(x) = base(x) + scaling·(x Aᵀ) Bᵀ`; `merge()` adds
  scaling·B·A into `base.weight` and sets `merged=True` (forward then uses only the base); `unmerge()` undoes it.
* `NF4` (given) — QLoRA's 16 NormalFloat levels.
* `nf4_quantize(w, block=64)` — flatten, per block divide by absmax, map to the nearest NF4 level; return
  `(codes uint8, absmax per block)`. `nf4_dequantize(codes, absmax, shape)` — the inverse.
* `DoRALinear(LoRALinear)` — add a trainable magnitude `m` = row norms of the base weight; forward uses
  W′ = m·V/‖V‖_row with V = base.weight + scaling·B·A (and the base bias).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

# given
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        return y if self.merged else y + self.scaling * (x @ self.A.T) @ self.B.T

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.scaling * self.B @ self.A
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.scaling * self.B @ self.A
            self.merged = False


def nf4_quantize(w, block=64):
    flat = w.reshape(-1, block)
    absmax = flat.abs().amax(1, keepdim=True).clamp_min(1e-12)
    codes = ((flat / absmax)[..., None] - NF4).abs().argmin(-1).to(torch.uint8)
    return codes, absmax.squeeze(1)


def nf4_dequantize(codes, absmax, shape):
    return (NF4[codes.long()] * absmax[:, None]).reshape(shape)


class DoRALinear(LoRALinear):
    def __init__(self, base, r=8, alpha=16.0):
        super().__init__(base, r, alpha)
        self.m = nn.Parameter(base.weight.detach().norm(dim=1))

    def forward(self, x):
        v = self.base.weight + self.scaling * self.B @ self.A
        return F.linear(x, self.m[:, None] * v / v.norm(dim=1, keepdim=True), self.base.bias)
