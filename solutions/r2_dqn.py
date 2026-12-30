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
        self.capacity, self.i, self.n = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.rng = np.random.default_rng(seed)

    def push(self, o, a, r, o2, d):
        self.obs[self.i], self.actions[self.i], self.rewards[self.i] = o, a, r
        self.next_obs[self.i], self.dones[self.i] = o2, d
        self.i = (self.i + 1) % self.capacity
        self.n = min(self.n + 1, self.capacity)

    def __len__(self):
        return self.n

    def sample(self, batch):
        idx = self.rng.choice(self.n, size=batch, replace=False)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in ("obs", "actions", "rewards", "next_obs", "dones")}


def dqn_targets(next_q_target, rewards, dones, gamma):
    return rewards + gamma * (1 - dones) * next_q_target.max(dim=1).values


def double_dqn_targets(next_q_online, next_q_target, rewards, dones, gamma):
    a = next_q_online.argmax(dim=1, keepdim=True)
    return rewards + gamma * (1 - dones) * next_q_target.gather(1, a).squeeze(1)


def huber(x, delta=1.0):
    ax = x.abs()
    return torch.where(ax <= delta, 0.5 * x ** 2, delta * (ax - 0.5 * delta))


def dqn_loss(q_net, target_net, batch, gamma, double=False):
    q = q_net(batch["obs"]).gather(1, batch["actions"][:, None]).squeeze(1)
    with torch.no_grad():
        nq_t = target_net(batch["next_obs"])
        if double:
            y = double_dqn_targets(q_net(batch["next_obs"]), nq_t, batch["rewards"], batch["dones"], gamma)
        else:
            y = dqn_targets(nq_t, batch["rewards"], batch["dones"], gamma)
    return huber(q - y).mean()
