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
    @staticmethod
    def forward(ctx, x, bits):
        raise NotImplementedError  # TODO: implement

    @staticmethod
    def backward(ctx, grad):
        raise NotImplementedError  # TODO: implement


def fake_quant_ste(x, bits):
    raise NotImplementedError  # TODO: implement


class QATLinear(nn.Linear):
    def __init__(self, in_f, out_f, bits=4, bias=True):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


def export_int(layer):
    raise NotImplementedError  # TODO: implement
