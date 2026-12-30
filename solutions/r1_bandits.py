"""
title: R1 D1 · Bandits: ε-greedy, UCB and Thompson sampling
week: 0
day: 1
level: easy
time: 40
tags: rl, bandits, exploration, course
core: yes

Implement three action-selection rules and the experiment loop. `Q` and `N` are arrays of estimated means and pull
counts; `rng` is a `numpy.random.Generator`.

* `update_mean(Q, N, a, r)` — increment `N[a]` and move `Q[a]` towards `r` with step `1/N[a]` (in place).
* `epsilon_greedy(Q, eps, rng)` — random arm with probability eps, else the argmax (ties → lowest index).
* `ucb(Q, N, t, c=2.0)` — pull any untried arm first (lowest index); else argmax of `Q + c*sqrt(ln t / N)`.
* `thompson(successes, failures, rng)` — sample from Beta(successes + 1, failures + 1) per arm; return the argmax.
* `run(bandit, method, steps, rng, eps=0.1, c=2.0)` — play `steps` rounds on a `tiny_rl.envs.BernoulliBandit` with
  method in {"eps", "ucb", "thompson"}; return the cumulative **regret** array (length `steps`):
  regret_t = Σ_{i≤t} (best mean − p[a_i]) (expected regret, using the true arm probabilities).
"""
import numpy as np


def update_mean(Q, N, a, r):
    N[a] += 1
    Q[a] += (r - Q[a]) / N[a]


def epsilon_greedy(Q, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(Q)))
    return int(np.argmax(Q))


def ucb(Q, N, t, c=2.0):
    untried = np.flatnonzero(N == 0)
    if untried.size:
        return int(untried[0])
    return int(np.argmax(Q + c * np.sqrt(np.log(t) / N)))


def thompson(successes, failures, rng):
    return int(np.argmax(rng.beta(successes + 1, failures + 1)))


def run(bandit, method, steps, rng, eps=0.1, c=2.0):
    k = bandit.k
    Q, N = np.zeros(k), np.zeros(k)
    succ, fail = np.zeros(k), np.zeros(k)
    regret, total = np.zeros(steps), 0.0
    for t in range(steps):
        if method == "eps":
            a = epsilon_greedy(Q, eps, rng)
        elif method == "ucb":
            a = ucb(Q, N, t + 1, c)
        else:
            a = thompson(succ, fail, rng)
        r = bandit.pull(a)
        update_mean(Q, N, a, r)
        succ[a] += r
        fail[a] += 1 - r
        total += bandit.best_mean - bandit.p[a]
        regret[t] = total
    return regret
