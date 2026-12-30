"""
title: GPT bug hunt — fix 7 planted bugs in a tiny GPT, including its KV cache
week: 27
day: 3
level: hard
time: 45
tags: pytorch, debugging, transformer, attention, kv-cache, interview-format
core: yes
stub: custom

Reported repeatedly for OpenAI's 2026 ML coding screen and similar rounds elsewhere: you get a small PyTorch GPT
that "runs but is wrong", must find the planted bugs, then make cached generation work. No tests are given in the real
round, so write your own checks as you go (the ones below are what a strong candidate writes).

The exercise file contains `TinyGPT`, `lm_loss(model, idx)` and `generate(model, idx, n_new, use_cache)` with **seven
planted bugs**: four in the forward pass and loss, three that only show up in the KV-cache path (one bug
spans two lines). Nothing crashes. For each fix add a
one-line `# FIX: ...` comment. (This file is the fixed reference.)

Checks to write yourself, in this order: (1) shapes; (2) causality — changing token t must not change logits before t;
(3) one attention layer equals `F.scaled_dot_product_attention(..., is_causal=True)` with the same weights;
(4) the loss falls to near zero on a repeated pattern; (5) cached logits equal full-forward logits at every step;
(6) cached and uncached greedy generation produce the same tokens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))   # (B, h, T, dh)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)          # FIX: past keys first, then the new ones (time order)
            v = torch.cat([cache[1], v], dim=2)
        S = k.shape[2]                                   # total keys (past + new)
        att = q @ k.transpose(-2, -1) / math.sqrt(self.dh)   # FIX: scale by sqrt(head dim), not sqrt(d_model)
        # query i (absolute position S - T + i) may see keys 0 .. S - T + i
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)  # FIX: offset by the cached length S - T
        att = att.masked_fill(~mask, float("-inf"))
        att = att.softmax(dim=-1)                        # FIX: normalise over keys (last dim)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)   # FIX: transpose heads back before merging
        return self.out(y), (k, v)


class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, cache=None):
        a, new_cache = self.attn(self.ln1(x), cache)
        x = x + a
        return x + self.mlp(self.ln2(x)), new_cache


class TinyGPT(nn.Module):
    def __init__(self, vocab=32, d_model=64, n_heads=4, n_layers=2, max_len=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d_model), nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx, caches=None):
        """idx (B, T) -> logits (B, T, vocab), new caches. With caches, idx holds only the new tokens."""
        past = 0 if caches is None else caches[0][0].shape[2]
        pos = torch.arange(past, past + idx.shape[1], device=idx.device)   # FIX: positions continue after the cache
        x = self.tok(idx) + self.pos(pos)
        new = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, None if caches is None else caches[i])
            new.append(c)
        return self.head(self.ln(x)), new


def lm_loss(model, idx):
    logits, _ = model(idx[:, :-1])                       # FIX: predict token t+1 from tokens <= t
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), idx[:, 1:].reshape(-1))


@torch.no_grad()
def generate(model, idx, n_new, use_cache=True):
    model.eval()
    if not use_cache:
        for _ in range(n_new):
            logits, _ = model(idx)
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        return idx
    logits, caches = model(idx)                          # prefill
    for _ in range(n_new):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        logits, caches = model(nxt, caches)              # decode one token
    return idx
