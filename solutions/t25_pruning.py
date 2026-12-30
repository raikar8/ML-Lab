"""
title: Compression S07 · Magnitude, 2:4, structured and Wanda pruning
week: 0
day: 7
level: medium
time: 40
tags: pruning, sparsity, llm, build-llm
core: yes

All functions return boolean masks (True = keep) with the weight's shape unless stated.

* `magnitude_mask(w, sparsity)` — drop the `int(sparsity·numel)` smallest |w| (global over the tensor).
* `two_four_mask(w)` — in every group of 4 consecutive weights (along the last dim) keep the 2 largest |w|.
* `channel_mask(w, keep)` — a 1-D mask over output rows keeping the `keep` rows with the largest L2 norm.
* `wanda_mask(w, x, sparsity)` — score |W_ij|·‖X_:,j‖₂ (x is (n, in)); in **each row** drop the `int(sparsity·in)`
  lowest scores.
* `apply_structured(linear, keep_rows)` — return a **new, smaller** `nn.Linear` containing only the kept output rows
  (and bias entries).
"""
import torch
from torch import nn


def magnitude_mask(w, sparsity):
    k = int(sparsity * w.numel())
    if k == 0:
        return torch.ones_like(w, dtype=torch.bool)
    idx = w.abs().flatten().argsort()[:k]
    mask = torch.ones(w.numel(), dtype=torch.bool)
    mask[idx] = False
    return mask.view_as(w)


def two_four_mask(w):
    g = w.reshape(-1, 4)
    keep = g.abs().topk(2, dim=1).indices
    return torch.zeros_like(g, dtype=torch.bool).scatter_(1, keep, True).reshape(w.shape)


def channel_mask(w, keep):
    mask = torch.zeros(w.shape[0], dtype=torch.bool)
    mask[w.norm(dim=1).topk(keep).indices] = True
    return mask


def wanda_mask(w, x, sparsity):
    score = w.abs() * x.norm(dim=0)[None, :]
    k = int(sparsity * w.shape[1])
    mask = torch.ones_like(w, dtype=torch.bool)
    if k:
        mask.scatter_(1, score.topk(k, dim=1, largest=False).indices, False)
    return mask


def apply_structured(linear, keep_rows):
    new = nn.Linear(linear.in_features, int(keep_rows.sum()), bias=linear.bias is not None)
    with torch.no_grad():
        new.weight.copy_(linear.weight[keep_rows])
        if linear.bias is not None:
            new.bias.copy_(linear.bias[keep_rows])
    return new
