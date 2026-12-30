"""
title: Inference S05 · Speculative sampling that preserves the target distribution
week: 0
day: 5
level: medium
time: 40
tags: inference, speculative-decoding, sampling, build-llm
core: yes

* `accept_or_resample(p, q, x, generator=None)` — p (target) and q (draft) are probability vectors, x the token the draft
  sampled. Accept x with probability min(1, p[x]/q[x]) → return `(x, True)`; otherwise sample from
  normalise(max(0, p − q)) → return `(token, False)`. Use `torch.rand((), generator=generator)` and
  `torch.multinomial(..., 1, generator=generator)`.
* `verify(p_rows, q_rows, drafts, p_bonus, generator=None)` — γ drafts with their target and draft distributions: go left
  to right with `accept_or_resample`, stop at the first rejection (keeping the resampled token); if all are accepted,
  append one token sampled from `p_bonus`. Return the list of emitted tokens (length 1…γ+1).
* `expected_tokens(alpha, gamma)` — (1 − α^(γ+1)) / (1 − α) (γ + 1 when α = 1).
"""

import torch

def accept_or_resample(p, q, x, generator=None):
    raise NotImplementedError  # TODO: implement


def verify(p_rows, q_rows, drafts, p_bonus, generator=None):
    raise NotImplementedError  # TODO: implement


def expected_tokens(alpha, gamma):
    raise NotImplementedError  # TODO: implement
