"""
title: R2 D2–D3 · DQN essentials: replay buffer, targets, Double DQN and the Huber loss
week: 0
day: 2
level: medium
time: 45
tags: rl, dqn, double-dqn, replay-buffer, pytorch, course
core: yes

* `ReplayBuffer(capacity, obs_dim, seed=0)` — circular buffer of NumPy arrays (`obs`, `actions`, `rewards`, `next_obs`,
  `dones`); `push(o, a, r, o2, d)` overwrites the oldest entry when full; `__len__`; `sample(batch)` returns a dict of
  torch tensors drawn uniformly **without replacement** from the stored entries (use `np.random.default_rng(seed)`).
* `dqn_targets(next_q_target, rewards, dones, gamma)` — y = r + γ·(1 − d)·max_a′ Q_target(s′, a′).
* `double_dqn_targets(next_q_online, next_q_target, rewards, dones, gamma)` — choose a′ with the online values,
  evaluate it with the target values.
* `huber(x, delta=1.0)` — 0.5x² for |x| ≤ δ, else δ(|x| − 0.5δ), elementwise (don't call `F.huber_loss`).
* `dqn_loss(q_net, target_net, batch, gamma, double=False)` — mean Huber loss between Q(s, a) and the (no-grad)
  targets.
"""

import numpy as np

import torch

class ReplayBuffer:
    def __init__(self, capacity, obs_dim, seed=0):
        raise NotImplementedError  # TODO: implement

    def push(self, o, a, r, o2, d):
        raise NotImplementedError  # TODO: implement

    def __len__(self):
        raise NotImplementedError  # TODO: implement

    def sample(self, batch):
        raise NotImplementedError  # TODO: implement


def dqn_targets(next_q_target, rewards, dones, gamma):
    raise NotImplementedError  # TODO: implement


def double_dqn_targets(next_q_online, next_q_target, rewards, dones, gamma):
    raise NotImplementedError  # TODO: implement


def huber(x, delta=1.0):
    raise NotImplementedError  # TODO: implement


def dqn_loss(q_net, target_net, batch, gamma, double=False):
    raise NotImplementedError  # TODO: implement
