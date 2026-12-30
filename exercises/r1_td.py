"""
title: R1 D4–D5 · Importance sampling, SARSA and Q-learning on CliffWalking
week: 0
day: 5
level: medium
time: 50
tags: rl, td-learning, q-learning, sarsa, importance-sampling, course
core: yes

* `ordinary_is(returns, ratios)` and `weighted_is(returns, ratios)` — estimates Σρ·G / N and Σρ·G / Σρ (0 if Σρ = 0).
* `epsilon_greedy(Q_row, eps, rng)` — as in the bandit exercise (ties → lowest index).
* `q_learning(env, episodes, alpha, gamma, eps, rng)` and `sarsa(env, …)` on `tiny_rl.envs.CliffWalking`
  (`reset()` → s; `step(a)` → `(s2, r, done)`; nS=48, nA=4). Start from Q = 0, act ε-greedily, and update with the
  Q-learning target r + γ·max Q(s′,·) or the SARSA target r + γ·Q(s′, a′) (a′ is the action you'll actually take next);
  no bootstrap when `done`. Return `(Q, episode_returns)`.
"""

import numpy as np

def ordinary_is(returns, ratios):
    raise NotImplementedError  # TODO: implement


def weighted_is(returns, ratios):
    raise NotImplementedError  # TODO: implement


def epsilon_greedy(Q_row, eps, rng):
    raise NotImplementedError  # TODO: implement


def q_learning(env, episodes, alpha, gamma, eps, rng):
    raise NotImplementedError  # TODO: implement


def sarsa(env, episodes, alpha, gamma, eps, rng):
    raise NotImplementedError  # TODO: implement
