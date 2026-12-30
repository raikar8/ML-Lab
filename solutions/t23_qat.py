"""
title: Compression S04 · Fake quantisation with a straight-through estimator
week: 0
day: 4
level: medium
time: 35
tags: quantization, qat, autograd, build-llm
core: no

* `FakeQuantSTE` — a `torch.autograd.Function`: `forward(ctx, x, bits)` symmetric per-tensor fake quantisation
  (s = max|x|/(2^(b−1) − 1)); `backward` passes the gradient straight through (return `grad, None`).
* `fake_quant_ste(x, bits)` — `FakeQuantSTE.apply(x, bits)`.
* `QATLinear(nn.Linear)` — `__init__(in_f, out_f, bits=4, bias=True)`; `forward` uses `fake_quant_ste(self.weight, bits)`
  in `F.linear` (weights only).
* `export_int(layer)` — after training, return `(q, s)`: integer codes (int8 tensor) and the scale of the layer's weight.
"""
import torch
import torch.nn.functional as F
from torch import nn


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits):
        qmax = 2 ** (bits - 1) - 1
        s = x.detach().abs().max().clamp_min(1e-12) / qmax
        return torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fake_quant_ste(x, bits):
    return FakeQuantSTE.apply(x, bits)


class QATLinear(nn.Linear):
    def __init__(self, in_f, out_f, bits=4, bias=True):
        super().__init__(in_f, out_f, bias)
        self.bits = bits

    def forward(self, x):
        return F.linear(x, fake_quant_ste(self.weight, self.bits), self.bias)


def export_int(layer):
    qmax = 2 ** (layer.bits - 1) - 1
    w = layer.weight.detach()
    s = w.abs().max().clamp_min(1e-12) / qmax
    return torch.clamp(torch.round(w / s), -qmax - 1, qmax).to(torch.int8), s
