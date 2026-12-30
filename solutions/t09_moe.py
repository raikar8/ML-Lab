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
        super().__init__()
        self.cfg = cfg
        self.n_experts, self.top_k = cfg.n_experts, cfg.top_k
        d_expert = cfg.d_ff or max(8, cfg.ffn_dim // cfg.top_k)
        self.experts = nn.ModuleList(SwiGLU(cfg, d_expert) for _ in range(cfg.n_experts))
        self.shared = nn.ModuleList(SwiGLU(cfg, d_expert) for _ in range(cfg.n_shared_experts))
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(cfg.n_experts))
        self.register_buffer("last_load", torch.zeros(cfg.n_experts))
        self.aux_loss = torch.zeros(())

    def route(self, x2):
        logits = self.router(x2)
        if self.cfg.router == "aux_free":
            scores = torch.sigmoid(logits)
            idx = torch.topk(scores + self.bias, self.top_k, dim=-1).indices
            w = scores.gather(-1, idx)
            return w / w.sum(-1, keepdim=True), idx, scores
        probs = torch.softmax(logits, dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        return w / w.sum(-1, keepdim=True), idx, probs

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        w, idx, probs = self.route(x2)
        out = torch.zeros_like(x2)
        for e, expert in enumerate(self.experts):
            token, slot = (idx == e).nonzero(as_tuple=True)
            if token.numel():
                out.index_add_(0, token, expert(x2[token]) * w[token, slot, None])
        for s in self.shared:
            out = out + s(x2)
        load = torch.bincount(idx.flatten(), minlength=self.n_experts).float()
        self.last_load = load.detach()
        self.aux_loss = self.n_experts * ((load / idx.numel()) * probs.mean(0)).sum()
        return out.view(shape)

    @torch.no_grad()
    def update_bias(self, gamma: float = 1e-3):
        self.bias += gamma * torch.sign(self.last_load.mean() - self.last_load)
