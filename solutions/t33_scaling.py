"""
title: Train S07 · Parameter counts, training FLOPs, Chinchilla sizing and a power-law fit
week: 0
day: 7
level: medium
time: 25
tags: build-llm, training, scaling-laws, chinchilla, moe
core: yes

Implement:

* `count_params(model, non_embedding=True)` — number of parameters, each tensor counted once (tied weights!), and
  without the `nn.Embedding` weights when `non_embedding` (Kaplan et al. count non-embedding parameters).
* `active_params(model)` — non-embedding parameters used per token: for every `TopKMoE` layer, subtract the
  parameters of the `n_experts − top_k` experts a token does not use (experts all have the same size).
* `train_flops(n_params, tokens)` → 6·N·D.
* `chinchilla_optimal(compute, tokens_per_param=20.0)` → `(N, D)` with `6·N·D = compute` and `D = k·N`.
* `fit_power_law(x, y)` → `(a, alpha)` for `y = a · x^(−alpha)`, by least squares on the logs (closed form or
  `torch.linalg.lstsq`; no external fitting library).
"""
import math

import torch
from torch import nn

from tiny_tf.ffn import TopKMoE


def count_params(model: nn.Module, non_embedding: bool = True) -> int:
    emb = {id(mod.weight) for mod in model.modules() if isinstance(mod, nn.Embedding)} if non_embedding else set()
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) in seen or id(p) in emb:
            continue
        seen.add(id(p))
        n += p.numel()
    return n


def active_params(model: nn.Module) -> int:
    n = count_params(model)
    for mod in model.modules():
        if isinstance(mod, TopKMoE):
            per_expert = sum(p.numel() for p in mod.experts[0].parameters())
            n -= (mod.n_experts - mod.top_k) * per_expert
    return n


def train_flops(n_params: float, tokens: float) -> float:
    return 6.0 * n_params * tokens


def chinchilla_optimal(compute: float, tokens_per_param: float = 20.0):
    n = math.sqrt(compute / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def fit_power_law(x, y):
    lx = torch.log(torch.as_tensor(x, dtype=torch.float64))
    ly = torch.log(torch.as_tensor(y, dtype=torch.float64))
    xm, ym = lx.mean(), ly.mean()
    slope = ((lx - xm) * (ly - ym)).sum() / ((lx - xm) ** 2).sum()
    intercept = ym - slope * xm
    return float(torch.exp(intercept)), float(-slope)
