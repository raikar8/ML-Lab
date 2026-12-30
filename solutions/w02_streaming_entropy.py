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
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    m = z.max()
    w = np.exp(z - m)
    s = w.sum()
    return float(m + np.log(s) - (w * z).sum() / s)


class StreamingEntropy:
    def __init__(self):
        self.m = -np.inf
        self.s = 0.0
        self.t = 0.0

    def update(self, chunk) -> None:
        z = np.asarray(chunk, dtype=float)
        z = z[np.isfinite(z)]
        if z.size == 0:
            return
        new_m = max(self.m, float(z.max()))
        scale = np.exp(self.m - new_m) if np.isfinite(self.m) else 0.0
        w = np.exp(z - new_m)
        self.s = self.s * scale + float(w.sum())
        self.t = self.t * scale + float((w * z).sum())
        self.m = new_m

    def value(self) -> float:
        return float(self.m + np.log(self.s) - self.t / self.s)
