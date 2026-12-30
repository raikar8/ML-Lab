"""
title: S09 · A top-k Mixture-of-Experts layer with two balancing schemes
week: 0
day: 9
level: hard
time: 60
tags: transformer, moe, routing, build-llm
core: yes

Implement `TopKMoE(FeedForward)` on top of `tiny_tf.ffn.SwiGLU` experts. Exact names: `experts` (ModuleList of
`SwiGLU(cfg, d_expert)` with `d_expert = cfg.d_ff or max(8, cfg.ffn_dim // cfg.top_k)`), `shared` (ModuleList of
`cfg.n_shared_experts` SwiGLUs of the same size), `router` (`nn.Linear(d, n_experts, bias=False)`), buffers `bias` and
`last_load` (zeros of length n_experts), attribute `aux_loss`.

* `route(x2)` for x2 of shape (N, d) → `(weights (N, k), idx (N, k), probs (N, E))`:
  - `cfg.router == "softmax_aux"`: probs = softmax(router logits); idx = top-k of probs; weights = those probs
    renormalised to sum to 1.
  - `cfg.router == "aux_free"`: scores = sigmoid(logits); idx = top-k of **scores + bias** (bias only affects
    selection); weights = the selected *scores* renormalised; return scores as `probs`.
* `forward(x)` — flatten to (N, d); for each expert run it **only on its tokens** and `index_add_` the weighted outputs;
  add every shared expert's output; set `last_load` = tokens per expert (`bincount` of idx) and
  `aux_loss = E · Σ_i f_i · P_i` with f = load / (N·k) and P = probs.mean(0). Return the original shape.
* `update_bias(gamma=1e-3)` — `bias += gamma * sign(mean(last_load) − last_load)` (under `torch.no_grad`).
"""

import torch

from torch import nn

from tiny_tf.ffn import FeedForward, SwiGLU

class TopKMoE(FeedForward):
    def __init__(self, cfg):
        raise NotImplementedError  # TODO: implement

    def route(self, x2):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement

    @torch.no_grad()
    def update_bias(self, gamma: float = 1e-3):
        raise NotImplementedError  # TODO: implement
