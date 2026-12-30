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
    if torch.rand((), generator=generator) < torch.clamp(p[x] / q[x], max=1.0):
        return int(x), True
    residual = torch.clamp(p - q, min=0)
    return int(torch.multinomial(residual / residual.sum(), 1, generator=generator)), False


def verify(p_rows, q_rows, drafts, p_bonus, generator=None):
    out = []
    for i, x in enumerate(drafts.tolist()):
        tok, ok = accept_or_resample(p_rows[i], q_rows[i], x, generator)
        out.append(tok)
        if not ok:
            return out
    out.append(int(torch.multinomial(p_bonus, 1, generator=generator)))
    return out


def expected_tokens(alpha, gamma):
    return gamma + 1 if alpha >= 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)
