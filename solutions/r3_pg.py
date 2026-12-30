"""
title: R3 D1–D3 · Returns, GAE, REINFORCE and the PPO clipped loss
week: 0
day: 3
level: medium
time: 50
tags: rl, policy-gradient, gae, ppo, pytorch, course
core: yes

1-D tensors over time steps of one rollout; `dones[t] = 1` means the episode ended after step t.

* `returns_to_go(rewards, dones, gamma)` — G_t = r_t + γ(1 − d_t)G_{t+1}, computed backwards (G after the last step = 0).
* `gae(rewards, values, dones, last_value, gamma, lam)` — δ_t = r_t + γ(1 − d_t)V_{t+1} − V_t (with V_T = `last_value`),
  Â_t = δ_t + γλ(1 − d_t)Â_{t+1}, backwards. Return the advantages.
* `reinforce_loss(logp, returns, baseline=None)` — −mean(logp · (returns − baseline)); baseline detached.
* `ppo_clip_loss(logp_new, logp_old, adv, eps=0.2)` — ratio = exp(logp_new − logp_old);
  −mean(min(ratio·adv, clip(ratio, 1−eps, 1+eps)·adv)). Also return the **clip fraction** (share of entries where
  |ratio − 1| > eps) as a float: `(loss, clip_frac)`.
"""
import torch


def returns_to_go(rewards, dones, gamma):
    out = torch.zeros_like(rewards)
    G = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * (1 - dones[t]) * G
        out[t] = G
    return out


def gae(rewards, values, dones, last_value, gamma, lam):
    T = len(rewards)
    adv = torch.zeros_like(rewards)
    next_v, next_a = last_value, 0.0
    for t in range(T - 1, -1, -1):
        nonterm = 1 - dones[t]
        delta = rewards[t] + gamma * nonterm * next_v - values[t]
        next_a = delta + gamma * lam * nonterm * next_a
        adv[t] = next_a
        next_v = values[t]
    return adv


def reinforce_loss(logp, returns, baseline=None):
    b = 0.0 if baseline is None else baseline.detach()
    return -(logp * (returns - b)).mean()


def ppo_clip_loss(logp_new, logp_old, adv, eps=0.2):
    ratio = torch.exp(logp_new - logp_old)
    loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv).mean()
    clip_frac = float(((ratio - 1).abs() > eps).float().mean())
    return loss, clip_frac
