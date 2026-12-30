"""
title: R1 D2–D3 · Bellman equations and dynamic programming
week: 0
day: 3
level: medium
time: 50
tags: rl, mdp, dynamic-programming, value-iteration, course
core: yes

`P` is a tabular model in Gymnasium toy-text layout: `P[s][a]` is a list of `(prob, next_state, reward, done)`.
Policies are arrays `pi[s, a]` of probabilities. A `done` transition contributes no future value.

* `policy_matrices(P, pi, nS)` — the policy's transition matrix `P_pi` (nS×nS, done transitions contribute zero
  probability mass to the next state, i.e. they lead "out" of the MDP) and expected one-step reward `r_pi` (nS).
* `evaluate_exact(P, pi, gamma, nS)` — solve v = r_pi + γ P_pi v with `np.linalg.solve`.
* `evaluate_iterative(P, pi, gamma, nS, tol=1e-10)` — repeated Bellman expectation backups until the max change < tol.
* `q_from_v(P, v, gamma, nS, nA)` — q(s, a) = Σ p·(r + γ·(1−done)·v(s′)).
* `value_iteration(P, gamma, nS, nA, tol=1e-10)` — return `(v, greedy_policy, n_sweeps)`; the policy is a one-hot
  `pi[s, a]` (argmax, ties → lowest action).
* `policy_iteration(P, gamma, nS, nA)` — start from the uniform policy; evaluate exactly, improve greedily, stop when the
  policy stops changing; return `(v, pi, n_iterations)`.
"""

import numpy as np

def policy_matrices(P, pi, nS):
    raise NotImplementedError  # TODO: implement


def evaluate_exact(P, pi, gamma, nS):
    raise NotImplementedError  # TODO: implement


def evaluate_iterative(P, pi, gamma, nS, tol=1e-10):
    raise NotImplementedError  # TODO: implement


def q_from_v(P, v, gamma, nS, nA):
    raise NotImplementedError  # TODO: implement


def value_iteration(P, gamma, nS, nA, tol=1e-10):
    raise NotImplementedError  # TODO: implement


def policy_iteration(P, gamma, nS, nA):
    raise NotImplementedError  # TODO: implement
