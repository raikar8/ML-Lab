"""
title: Compression S08–S09 · Distillation loss and SVD low-rank factorisation
week: 0
day: 8
level: medium
time: 35
tags: distillation, low-rank, svd, build-llm
core: yes

* `kd_loss(student, teacher, T=2.0, labels=None, alpha=0.5)` — α·T²·KL(softmax(teacher/T) ‖ softmax(student/T))
  (batch mean) + (1−α)·cross-entropy(student, labels); just the KL term (times T²) when labels is None. Use
  `F.log_softmax` and `F.kl_div(..., log_target=True, reduction="batchmean")`.
* `svd_factorise(w, rank)` — return `(A, B)` with A = U_r·diag(S_r) (out × r) and B = V_rᵀ (r × in).
* `low_rank_linear(linear, rank)` — replace an `nn.Linear` by `nn.Sequential(nn.Linear(in, r, bias=False),
  nn.Linear(r, out, bias=linear.bias is not None))` initialised from the SVD (the bias goes on the second layer).
* `rank_for_energy(w, energy=0.9)` — the smallest r whose top-r singular values hold at least `energy` of Σσ².
"""
import torch
import torch.nn.functional as F
from torch import nn


def kd_loss(student, teacher, T=2.0, labels=None, alpha=0.5):
    soft = F.kl_div(F.log_softmax(student / T, -1), F.log_softmax(teacher / T, -1), log_target=True,
                    reduction="batchmean") * T * T
    if labels is None:
        return soft
    return alpha * soft + (1 - alpha) * F.cross_entropy(student, labels)


def svd_factorise(w, rank):
    U, S, Vh = torch.linalg.svd(w, full_matrices=False)
    return U[:, :rank] * S[:rank], Vh[:rank]


def low_rank_linear(linear, rank):
    A, B = svd_factorise(linear.weight.detach(), rank)
    first = nn.Linear(linear.in_features, rank, bias=False)
    second = nn.Linear(rank, linear.out_features, bias=linear.bias is not None)
    with torch.no_grad():
        first.weight.copy_(B)
        second.weight.copy_(A)
        if linear.bias is not None:
            second.bias.copy_(linear.bias)
    return nn.Sequential(first, second)


def rank_for_energy(w, energy=0.9):
    s2 = torch.linalg.svdvals(w) ** 2
    frac = torch.cumsum(s2, 0) / s2.sum()
    return int((frac < energy).sum().item()) + 1
