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
    raise NotImplementedError  # TODO: implement


def epsilon_greedy(Q, eps, rng):
    raise NotImplementedError  # TODO: implement


def ucb(Q, N, t, c=2.0):
    raise NotImplementedError  # TODO: implement


def thompson(successes, failures, rng):
    raise NotImplementedError  # TODO: implement


def run(bandit, method, steps, rng, eps=0.1, c=2.0):
    raise NotImplementedError  # TODO: implement
