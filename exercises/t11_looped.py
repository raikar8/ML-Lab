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
    raise NotImplementedError  # TODO: implement


class LoopedLM(DecoderLM):
    def make_blocks(self):
        raise NotImplementedError  # TODO: implement

    def new_cache(self, n_loops=None):
        raise NotImplementedError  # TODO: implement

    def forward(self, idx, cache=None, n_loops=None, return_exit=False):
        raise NotImplementedError  # TODO: implement
