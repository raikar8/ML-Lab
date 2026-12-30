"""
title: Entropy of a softmax over a logit stream in one pass, O(1) memory, numerically stable
week: 2
day: 3
level: medium
time: 25
tags: numerics, log-sum-exp, streaming, online-softmax, information-theory, interview-format
core: yes

Reported in late-2026 OpenAI ML coding rounds as a "numerical" problem: the logits of a huge vocabulary (or a long
stream of scores) arrive in chunks; compute the entropy of `p = softmax(z)` **without storing the logits** and without
overflow. It is the same trick as online softmax in FlashAttention (week 14).

Use `H = log Z − (Σ e^{z_i} z_i) / Z` with `Z = Σ e^{z_i}`. Keep a running max `m`, `s = Σ e^{z_i − m}` and
`t = Σ e^{z_i − m} · z_i`; when the max grows from `m` to `m'`, rescale both sums by `e^{m − m'}`. At the end
`H = m + log s − t / s`.

`StreamingEntropy` with `update(chunk)` (a 1-D NumPy array, possibly empty, values may be huge like 1e4 or −inf) and
`value()` → entropy in nats. Also `entropy_reference(z)` (one-shot, stable) to compare against. `-inf` logits have
probability 0 and contribute nothing. Memory must not grow with the number of chunks.
"""

import numpy as np

def entropy_reference(z):
    raise NotImplementedError  # TODO: implement


class StreamingEntropy:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def update(self, chunk) -> None:
        raise NotImplementedError  # TODO: implement

    def value(self) -> float:
        raise NotImplementedError  # TODO: implement
