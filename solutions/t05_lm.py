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
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = POS.get(cfg.pos)(cfg)
        self.blocks = nn.ModuleList(Block.from_config(cfg, self.pos) for _ in range(cfg.n_layers))
        self.norm = NORM.get(cfg.norm)(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def new_cache(self):
        return [b.attn.new_cache() for b in self.blocks]

    def forward(self, idx, cache=None):
        start = cache[0].next_position() if cache else 0
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.pos.embed(self.embed(idx), positions)
        for i, b in enumerate(self.blocks):
            x = b(x, positions, None if cache is None else cache[i])
        return self.head(self.norm(x))

    def loss(self, idx, targets):
        logits = self(idx)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def sample(logits, temperature=0.0, top_k=None, top_p=None, generator=None):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, -1)
        drop = probs.cumsum(-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
