"""
title: S11 · A looped (recurrent-depth) LM with an exit gate
week: 0
day: 11
level: hard
time: 60
tags: transformer, looped, recurrent-depth, oop, build-llm
core: no

Reuse by inheritance: subclass `tiny_tf.model.DecoderLM` (which builds `embed`, `pos`, `norm`, `head` and calls
`self.make_blocks()` in its `__init__`).

* `exit_distribution(lambdas)` — list of n tensors λ_i (same shape); return a stacked tensor (n, …) with
  p_i = λ_i · ∏_{j<i} (1 − λ_j) for i < n and p_n = ∏_{j<n} (1 − λ_j), so the p's sum to 1.
* `LoopedLM(DecoderLM)`:
  - `make_blocks()` creates `self.prelude`, `self.core`, `self.coda` (ModuleLists of `Block.from_config(cfg, self.pos)`
    with `cfg.n_prelude`, `cfg.n_core`, `cfg.n_coda` blocks), `self.inject` = `nn.Linear(2d, d, bias=False)` if
    `cfg.inject_input` else None, `self.exit_gate = nn.Linear(d, 1)`; return `[]`.
  - `new_cache(n_loops=None)` — caches for prelude + (core + coda) × n_loops layers, in that order.
  - `forward(idx, cache=None, n_loops=None, return_exit=False)` — e = prelude(embedded input); h = e; each loop: if
    injecting, h = inject(cat[h, e]); h = core(h); y = coda(h); logits_i = head(norm(y)); λ_i = sigmoid(exit_gate(h))
    (squeeze the last dim). Output Σ p_i · logits_i; with `return_exit=True` also return the stacked p.
"""
import torch
from torch import nn

from tiny_tf.block import Block
from tiny_tf.model import DecoderLM


def exit_distribution(lambdas):
    survive = torch.ones_like(lambdas[0])
    probs = []
    for i, lam in enumerate(lambdas):
        probs.append(survive if i == len(lambdas) - 1 else lam * survive)
        survive = survive * (1 - lam)
    return torch.stack(probs)


class LoopedLM(DecoderLM):
    def make_blocks(self):
        c = self.cfg
        self.prelude = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_prelude))
        self.core = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_core))
        self.coda = nn.ModuleList(Block.from_config(c, self.pos) for _ in range(c.n_coda))
        self.inject = nn.Linear(2 * c.d_model, c.d_model, bias=False) if c.inject_input else None
        self.exit_gate = nn.Linear(c.d_model, 1)
        return []

    def new_cache(self, n_loops=None):
        n = n_loops or self.cfg.n_loops
        return [b.attn.new_cache() for b in list(self.prelude) + (list(self.core) + list(self.coda)) * n]

    def forward(self, idx, cache=None, n_loops=None, return_exit=False):
        n = n_loops or self.cfg.n_loops
        start = cache[0].next_position() if cache else 0
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        it = iter(cache) if cache is not None else None
        nxt = (lambda: next(it)) if it is not None else (lambda: None)
        e = self.pos.embed(self.embed(idx), positions)
        for b in self.prelude:
            e = b(e, positions, nxt())
        h, per_loop, lambdas = e, [], []
        for _ in range(n):
            if self.inject is not None:
                h = self.inject(torch.cat([h, e], dim=-1))
            for b in self.core:
                h = b(h, positions, nxt())
            y = h
            for b in self.coda:
                y = b(y, positions, nxt())
            per_loop.append(self.head(self.norm(y)))
            lambdas.append(torch.sigmoid(self.exit_gate(h)).squeeze(-1))
        p = exit_distribution(lambdas)
        logits = sum(pi[..., None] * lg for pi, lg in zip(p, per_loop))
        return (logits, p) if return_exit else logits
