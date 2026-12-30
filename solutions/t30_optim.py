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
    seen, decay, no_decay = set(), [], []
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def clip_grad_norm(params, max_norm: float) -> float:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    norm = torch.sqrt(sum((g.detach().double() ** 2).sum() for g in grads)).item()
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return norm
