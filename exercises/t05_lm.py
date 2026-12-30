"""
title: S05 · The language model: embeddings, blocks, tied head, loss and sampling
week: 0
day: 5
level: medium
time: 45
tags: transformer, language-model, sampling, oop, build-llm
core: yes

Assemble a decoder-only LM from `tiny_tf` parts — composition plus the registries.

* `TinyLM(cfg)` (an `nn.Module`) with **exact attribute names** `embed` (`nn.Embedding(V, d)`), `pos`
  (`POS.get(cfg.pos)(cfg)`), `blocks` (`nn.ModuleList` of `Block.from_config(cfg, self.pos)` × n_layers), `norm`
  (`NORM.get(cfg.norm)(cfg.d_model)`), `head` (`nn.Linear(d, V, bias=False)`) with `head.weight = embed.weight`
  (weight tying). Initialise every `nn.Linear`/`nn.Embedding` weight from N(0, 0.02²) (and biases to 0) with a
  method `init_weights(module)` applied via `self.apply(self.init_weights)`; with PyTorch's default N(0, 1) embedding
  init, tied logits are huge and the initial loss is far above ln V.
* `forward(idx, cache=None)` — positions start at `cache[0].next_position()` if a cache is given, else 0; embed, add
  absolute positions with `self.pos.embed(x, positions)`, run the blocks (passing `cache[i]`), norm, head → logits.
* `new_cache()` — one `block.attn.new_cache()` per block.
* `loss(idx, targets)` — mean cross-entropy over all positions.
* `sample(logits, temperature=0.0, top_k=None, top_p=None, generator=None)` — greedy if temperature is 0; else
  divide by temperature, keep the top-k logits (others −inf), keep the smallest set of tokens whose probability reaches
  top_p, and sample with `torch.multinomial`. Returns shape (B, 1).
"""

import torch

import torch.nn.functional as F

from torch import nn

from tiny_tf.block import Block

from tiny_tf.registry import NORM, POS

class TinyLM(nn.Module):
    def __init__(self, cfg):
        raise NotImplementedError  # TODO: implement

    def init_weights(self, module):
        raise NotImplementedError  # TODO: implement

    def new_cache(self):
        raise NotImplementedError  # TODO: implement

    def forward(self, idx, cache=None):
        raise NotImplementedError  # TODO: implement

    def loss(self, idx, targets):
        raise NotImplementedError  # TODO: implement


def sample(logits, temperature=0.0, top_k=None, top_p=None, generator=None):
    raise NotImplementedError  # TODO: implement
