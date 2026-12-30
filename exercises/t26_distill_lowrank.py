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
    raise NotImplementedError  # TODO: implement


def svd_factorise(w, rank):
    raise NotImplementedError  # TODO: implement


def low_rank_linear(linear, rank):
    raise NotImplementedError  # TODO: implement


def rank_for_energy(w, energy=0.9):
    raise NotImplementedError  # TODO: implement
