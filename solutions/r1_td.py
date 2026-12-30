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
    returns, ratios = np.asarray(returns, float), np.asarray(ratios, float)
    return float((ratios * returns).sum() / len(returns))


def weighted_is(returns, ratios):
    returns, ratios = np.asarray(returns, float), np.asarray(ratios, float)
    s = ratios.sum()
    return float((ratios * returns).sum() / s) if s > 0 else 0.0


def epsilon_greedy(Q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(Q_row)))
    return int(np.argmax(Q_row))


def q_learning(env, episodes, alpha, gamma, eps, rng):
    Q = np.zeros((env.nS, env.nA))
    returns = []
    for _ in range(episodes):
        s, done, total = env.reset(), False, 0.0
        while not done:
            a = epsilon_greedy(Q[s], eps, rng)
            s2, r, done = env.step(a)
            target = r + (0.0 if done else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
            s, total = s2, total + r
        returns.append(total)
    return Q, returns


def sarsa(env, episodes, alpha, gamma, eps, rng):
    Q = np.zeros((env.nS, env.nA))
    returns = []
    for _ in range(episodes):
        s, done, total = env.reset(), False, 0.0
        a = epsilon_greedy(Q[s], eps, rng)
        while not done:
            s2, r, done = env.step(a)
            a2 = epsilon_greedy(Q[s2], eps, rng)
            target = r + (0.0 if done else gamma * Q[s2, a2])
            Q[s, a] += alpha * (target - Q[s, a])
            s, a, total = s2, a2, total + r
        returns.append(total)
    return Q, returns
