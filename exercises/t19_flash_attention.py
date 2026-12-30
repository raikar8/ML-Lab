"""
title: Inference S06 · Tiled attention with an online softmax
week: 0
day: 6
level: hard
time: 50
tags: inference, flashattention, online-softmax, kernels, build-llm
core: yes

* `online_softmax_update(m, l, o, s, v_block)` — one step of the online softmax for a query block: `m` (running max,
  shape (…, Tq)), `l` (running denominator), `o` (running unnormalised output (…, Tq, D)), `s` new scores (…, Tq, Tk)
  and `v_block` (…, Tk, D). Return the new `(m, l, o)`: m' = max(m, rowmax(s)); rescale l and o by exp(m − m');
  add exp(s − m')'s row sums to l and exp(s − m')·v to o.
* `flash_attention(q, k, v, block=16, causal=True)` — process query blocks and, for each, key blocks of size `block`,
  using `online_softmax_update`; skip key blocks entirely in the future; mask partially future entries with −inf;
  finish with o / l. Never build the full T×T score matrix (each score tile is at most block × block).
"""

import math

import torch

def online_softmax_update(m, l, o, s, v_block):
    raise NotImplementedError  # TODO: implement


def flash_attention(q, k, v, block: int = 16, causal: bool = True):
    raise NotImplementedError  # TODO: implement
