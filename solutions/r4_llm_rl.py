"""
title: R4 D3–D4 · RL for LLMs: Bradley–Terry, DPO, GRPO/RLOO/Dr. GRPO advantages and pass@k
week: 0
day: 4
level: medium
time: 50
tags: rl, rlhf, dpo, grpo, rlvr, llm, course
core: yes

* `sequence_logprob(logits, tokens, mask)` — logits (B, T, V), tokens (B, T), mask (B, T) with 1 on response tokens:
  Σ_t mask·log_softmax(logits)[token] per sequence → (B,).
* `bt_loss(r_chosen, r_rejected)` — mean −log σ(r_c − r_r) (use `F.logsigmoid` for stability).
* `dpo_loss(pi_c, pi_r, ref_c, ref_r, beta)` — sequence log-probs of chosen/rejected under policy and reference; mean
  −log σ(β[(pi_c − ref_c) − (pi_r − ref_r)]).
* `grpo_advantages(rewards, group, scale=True, eps=1e-6)` — rewards (N·group,) ordered group by group; subtract each
  group's mean and, if `scale`, divide by its (population) std + eps. `scale=False` is the Dr. GRPO variant.
* `rloo_advantages(rewards, group)` — r_i minus the mean of the **other** group − 1 rewards.
* `pass_at_k(n, c, k)` — unbiased estimator 1 − C(n−c, k)/C(n, k) (1.0 if n − c < k).
"""
import math

import torch
import torch.nn.functional as F


def sequence_logprob(logits, tokens, mask):
    lp = torch.log_softmax(logits.float(), -1).gather(-1, tokens[..., None]).squeeze(-1)
    return (lp * mask).sum(-1)


def bt_loss(r_chosen, r_rejected):
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta):
    return -F.logsigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))).mean()


def grpo_advantages(rewards, group, scale=True, eps=1e-6):
    r = rewards.view(-1, group)
    a = r - r.mean(1, keepdim=True)
    if scale:
        a = a / (r.std(1, unbiased=False, keepdim=True) + eps)
    return a.reshape(-1)


def rloo_advantages(rewards, group):
    r = rewards.view(-1, group)
    others = (r.sum(1, keepdim=True) - r) / (group - 1)
    return (r - others).reshape(-1)


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
