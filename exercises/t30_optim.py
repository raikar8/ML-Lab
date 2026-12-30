"""
title: Train S03 · Weight-decay groups, warmup + cosine schedule and gradient clipping from scratch
week: 0
day: 3
level: medium
time: 25
tags: build-llm, training, optimiser, adamw, schedule, clipping
core: yes

Implement the optimiser side of LM training:

* `param_groups(model, weight_decay)` → two AdamW groups: `[{"params": matrices, "weight_decay": weight_decay},
  {"params": vectors, "weight_decay": 0.0}]`, where matrices are parameters with `dim() >= 2` (linear and embedding
  weights) and vectors everything else (norm gains, biases). Tied weights appear once. Skip `requires_grad=False`.
* `lr_at(step, max_lr, warmup, total, min_lr=0.0)` — linear warmup `max_lr · (step + 1) / warmup` for
  `step < warmup`; cosine from `max_lr` to `min_lr` between `warmup` and `total`; `min_lr` from `total` on.
* `clip_grad_norm(params, max_norm)` — compute the global L2 norm of all gradients (params with `grad is None` are
  skipped), and if it exceeds `max_norm`, scale every gradient in place by `max_norm / (norm + 1e-6)`. Return the norm
  **before** clipping, as a float. Don't call `torch.nn.utils.clip_grad_norm_`.
"""

import math

import torch

def param_groups(model, weight_decay: float) -> list:
    raise NotImplementedError  # TODO: implement


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    raise NotImplementedError  # TODO: implement


def clip_grad_norm(params, max_norm: float) -> float:
    raise NotImplementedError  # TODO: implement
