"""
title: Train S02 · GPT-2 initialisation and the three sanity checks
week: 0
day: 2
level: medium
time: 25
tags: build-llm, training, initialisation, debugging
core: yes

Implement, for any `tiny_tf` model:

* `expected_init_loss(vocab_size)` → ln V, the cross-entropy of a uniform prediction.
* `init_gpt2(model, n_layers, std=0.02)` — every `nn.Linear` and `nn.Embedding` weight ~ N(0, std), biases zero, and
  the layers that write into the residual stream (module names ending in `wo`, `down`, `w2` or `out_proj`) with std
  `std / sqrt(2 · n_layers)`. Return the model.
* `missing_grads(model)` → names of parameters whose `.grad` is `None` or contains a non-finite value (call it after
  one `backward()`; an empty list means every parameter is connected to the loss).
* `overfit_one_batch(model, x, y, steps=200, lr=3e-3)` → list of losses from training with AdamW on the single batch
  `(x, y)` using `model.loss(x, y)`. A correct model drives it well below 1.0.
"""
import math

import torch
from torch import nn

RESIDUAL_OUT = ("wo", "down", "w2", "out_proj")


def expected_init_loss(vocab_size: int) -> float:
    return math.log(vocab_size)


def init_gpt2(model: nn.Module, n_layers: int, std: float = 0.02) -> nn.Module:
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            s = std / math.sqrt(2 * n_layers) if name.split(".")[-1] in RESIDUAL_OUT else std
            nn.init.normal_(mod.weight, std=s)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)
    return model


def missing_grads(model: nn.Module) -> list:
    return [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]


def overfit_one_batch(model: nn.Module, x, y, steps: int = 200, lr: float = 3e-3) -> list:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    model.train()
    for _ in range(steps):
        loss = model.loss(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
