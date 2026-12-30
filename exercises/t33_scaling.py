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
    raise NotImplementedError  # TODO: implement


def active_params(model: nn.Module) -> int:
    raise NotImplementedError  # TODO: implement


def train_flops(n_params: float, tokens: float) -> float:
    raise NotImplementedError  # TODO: implement


def chinchilla_optimal(compute: float, tokens_per_param: float = 20.0):
    raise NotImplementedError  # TODO: implement


def fit_power_law(x, y):
    raise NotImplementedError  # TODO: implement
