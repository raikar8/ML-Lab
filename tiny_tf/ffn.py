"""Feed-forward sublayers.

    GELUMLP            GPT-2 style: W2 · GELU(W1 x)   (Hendrycks & Gimpel 2016, arXiv 1606.08415)
    SwiGLU             Shazeer 2020, arXiv 2002.05202: W2 · (SiLU(W1 x) ⊙ W3 x)
    TopKMoE            sparse experts: Shazeer et al. 2017 (arXiv 1701.06538), Switch (Fedus et al. 2021, arXiv
                       2101.03961) load-balancing loss, Mixtral top-2 (arXiv 2401.04088)
                       + shared experts (DeepSeekMoE, arXiv 2401.06066)
                       + auxiliary-loss-free balancing by a selection bias (DeepSeek-V3, arXiv 2412.19437 §2.1.2)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .registry import FFN


class FeedForward(nn.Module):
    aux_loss: torch.Tensor | None = None


@FFN.register("gelu")
class GELUMLP(FeedForward):
    def __init__(self, cfg, d_ff: int | None = None):
        super().__init__()
        d_ff = d_ff or cfg.ffn_dim
        self.up = nn.Linear(cfg.d_model, d_ff)
        self.down = nn.Linear(d_ff, cfg.d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


@FFN.register("swiglu")
class SwiGLU(FeedForward):
    def __init__(self, cfg, d_ff: int | None = None):
        super().__init__()
        d_ff = d_ff or cfg.ffn_dim
        self.w1 = nn.Linear(cfg.d_model, d_ff, bias=False)     # gate
        self.w3 = nn.Linear(cfg.d_model, d_ff, bias=False)     # value
        self.w2 = nn.Linear(d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


@FFN.register("moe")
class TopKMoE(FeedForward):
    """Each token is processed by its top-k experts, weighted by the router; optional always-on shared experts.

    router="softmax_aux": p = softmax(x W_r); pick top-k by p; weights = renormalised top-k p;
        aux loss (Switch eq. 4) = E · Σ_i f_i · P_i, f_i = fraction of assignments to expert i, P_i = mean p_i.
    router="aux_free": s = sigmoid(x W_r); pick top-k by s + b (bias b only affects *selection*);
        weights = renormalised s of the picked experts; after each step b_i += γ·sign(mean_load − load_i).
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_experts, self.top_k = cfg.n_experts, cfg.top_k
        d_expert = cfg.d_ff or max(8, cfg.ffn_dim // cfg.top_k)    # fine-grained: smaller experts
        self.experts = nn.ModuleList(SwiGLU(cfg, d_expert) for _ in range(cfg.n_experts))
        self.shared = nn.ModuleList(SwiGLU(cfg, d_expert) for _ in range(cfg.n_shared_experts))
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.register_buffer("bias", torch.zeros(cfg.n_experts))      # aux-free selection bias (not a parameter)
        self.register_buffer("last_load", torch.zeros(cfg.n_experts))
        self.aux_loss = torch.zeros(())

    def route(self, x2):                     # x2: (N, d) → (weights (N, k), idx (N, k), probs (N, E))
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
        f = load / idx.numel()
        self.aux_loss = self.n_experts * (f * probs.mean(0)).sum()
        return out.view(shape)

    @torch.no_grad()
    def update_bias(self, gamma: float = 1e-3) -> None:
        """DeepSeek-V3's bias update after a training step: push under-loaded experts up, over-loaded down."""
        load = self.last_load
        self.bias += gamma * torch.sign(load.mean() - load)
