"""Decoder-only language models assembled from blocks.

DecoderLM: embeddings → (absolute PE) → n_layers × Block → final norm → LM head (tied to the embeddings,
Press & Wolf 2017, arXiv 1608.05859).

LoopedLM(DecoderLM): a recurrent-depth model. A *prelude* encodes the input, a weight-tied *core* is applied
`n_loops` times (re-injecting the prelude output each loop, as in Huginn — Geiping et al. 2025, arXiv 2502.05171), and
a *coda* decodes. After every loop an exit gate λ_i = σ(w·h) gives the probability of stopping there; the output is
the probability-weighted mixture of the per-loop logits with p_i = λ_i ∏_{j<i}(1 − λ_j) and the remainder on the last
loop — the scheme of Ouro (Zhu et al. 2025, arXiv 2510.25741). Shipped looped models in 2026 include NVIDIA's
Dory1.0-4B (prelude/core/coda, 1–4 loops) and Thinking Machines' Inkling 2 Mini (middle layers looped).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .block import Block
from .config import ModelConfig
from .ffn import TopKMoE
from .registry import NORM, POS


class DecoderLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = POS.get(cfg.pos)(cfg)
        self.blocks = nn.ModuleList(self.make_blocks())
        self.norm = NORM.get(cfg.norm)(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self.apply(self._init)

    def make_blocks(self) -> list[Block]:
        if self.cfg.layer_pattern:                       # hybrid: 'M' = Mamba mixer, 'A' = cfg.attention
            pat = self.cfg.layer_pattern
            kinds = [pat[i % len(pat)] for i in range(self.cfg.n_layers)]
            return [Block.from_config(self.cfg.with_(attention="mamba") if k == "M" else self.cfg, self.pos)
                    for k in kinds]
        return [Block.from_config(self.cfg, self.pos) for _ in range(self.cfg.n_layers)]

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    # ---- caches -------------------------------------------------------------------------------
    def new_cache(self) -> list:
        return [b.attn.new_cache() for b in self.blocks]

    @staticmethod
    def next_position(cache) -> int:
        return 0 if not cache else cache[0].next_position()

    # ---- forward ------------------------------------------------------------------------------
    def hidden(self, idx, positions, cache=None):
        x = self.pos.embed(self.embed(idx), positions)
        for i, block in enumerate(self.blocks):
            x = block(x, positions, None if cache is None else cache[i])
        return x

    def forward(self, idx: torch.Tensor, cache: list | None = None) -> torch.Tensor:
        start = self.next_position(cache)
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        return self.head(self.norm(self.hidden(idx, positions, cache)))

    def loss(self, idx, targets, aux_weight: float = 0.01) -> torch.Tensor:
        logits = self(idx)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return ce + aux_weight * self.aux_loss()

    def aux_loss(self) -> torch.Tensor:
        terms = [m.aux_loss for m in self.modules() if isinstance(m, TopKMoE) and m.cfg.router == "softmax_aux"]
        return torch.stack(terms).sum() if terms else torch.zeros(())

    # ---- decoding -----------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.0, top_k: int | None = None,
                 top_p: float | None = None, use_cache: bool = True, generator=None) -> torch.Tensor:
        cache = self.new_cache() if use_cache else None
        logits = self(idx, cache)[:, -1]
        out = idx
        for _ in range(max_new_tokens):
            nxt = sample(logits, temperature, top_k, top_p, generator)
            out = torch.cat([out, nxt], dim=1)
            logits = (self(nxt, cache) if use_cache else self(out))[:, -1]
        return out


def sample(logits, temperature=0.0, top_k=None, top_p=None, generator=None):
    """Greedy when temperature == 0; otherwise temperature → top-k → top-p (nucleus, Holtzman et al. 2019,
    arXiv 1904.09751) → sample."""
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        cum = torch.softmax(sorted_logits, -1).cumsum(-1)
        drop = cum - torch.softmax(sorted_logits, -1) > top_p          # keep the smallest set reaching top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)


class LoopedLM(DecoderLM):
    """Prelude → (weight-tied core) × n_loops → coda, with input injection and a learned exit gate."""

    def make_blocks(self) -> list[Block]:
        c = self.cfg
        self.prelude = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_prelude))
        self.core = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_core))
        self.coda = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_coda))
        self.inject = nn.Linear(2 * c.d_model, c.d_model, bias=False) if c.inject_input else None
        self.exit_gate = nn.Linear(c.d_model, 1)
        return []                                   # self.blocks unused: the layout is prelude/core/coda

    def new_cache(self, n_loops: int | None = None) -> list:
        n = n_loops or self.cfg.n_loops
        layers = list(self.prelude) + (list(self.core) + list(self.coda)) * n
        return [b.attn.new_cache() for b in layers]

    def forward(self, idx, cache=None, n_loops: int | None = None, return_exit: bool = False):
        n = n_loops or self.cfg.n_loops
        start = 0 if not cache else cache[0].next_position()
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        caches = iter(cache) if cache is not None else None
        nxt = (lambda: next(caches)) if caches is not None else (lambda: None)
        e = self.pos.embed(self.embed(idx), positions)
        for b in self.prelude:
            e = b(e, positions, nxt())
        h, logits_per_loop, lambdas = e, [], []
        for _ in range(n):
            if self.inject is not None:
                h = self.inject(torch.cat([h, e], dim=-1))
            for b in self.core:
                h = b(h, positions, nxt())
            y = h
            for b in self.coda:
                y = b(y, positions, nxt())
            logits_per_loop.append(self.head(self.norm(y)))
            lambdas.append(torch.sigmoid(self.exit_gate(h)).squeeze(-1))
        probs = exit_distribution(lambdas)                                     # (n, B, T)
        logits = sum(p[..., None] * lg for p, lg in zip(probs, logits_per_loop))
        return (logits, probs) if return_exit else logits


def exit_distribution(lambdas: list[torch.Tensor]) -> torch.Tensor:
    """p_i = λ_i ∏_{j<i}(1 − λ_j); the last step takes all remaining mass, so Σ_i p_i = 1."""
    survive = torch.ones_like(lambdas[0])
    probs = []
    for i, lam in enumerate(lambdas):
        p = survive if i == len(lambdas) - 1 else lam * survive
        probs.append(p)
        survive = survive * (1 - lam)
    return torch.stack(probs)
