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
    P_pi, r_pi = np.zeros((nS, nS)), np.zeros(nS)
    for s in range(nS):
        for a, outs in P[s].items():
            for prob, s2, r, done in outs:
                r_pi[s] += pi[s, a] * prob * r
                if not done:
                    P_pi[s, s2] += pi[s, a] * prob
    return P_pi, r_pi


def evaluate_exact(P, pi, gamma, nS):
    P_pi, r_pi = policy_matrices(P, pi, nS)
    return np.linalg.solve(np.eye(nS) - gamma * P_pi, r_pi)


def evaluate_iterative(P, pi, gamma, nS, tol=1e-10):
    P_pi, r_pi = policy_matrices(P, pi, nS)
    v = np.zeros(nS)
    while True:
        v_new = r_pi + gamma * P_pi @ v
        if np.max(np.abs(v_new - v)) < tol:
            return v_new
        v = v_new


def q_from_v(P, v, gamma, nS, nA):
    q = np.zeros((nS, nA))
    for s in range(nS):
        for a in range(nA):
            q[s, a] = sum(p * (r + gamma * (0.0 if d else v[s2])) for p, s2, r, d in P[s][a])
    return q


def value_iteration(P, gamma, nS, nA, tol=1e-10):
    v, sweeps = np.zeros(nS), 0
    while True:
        sweeps += 1
        v_new = q_from_v(P, v, gamma, nS, nA).max(1)
        if np.max(np.abs(v_new - v)) < tol:
            v = v_new
            break
        v = v_new
    pi = np.eye(nA)[q_from_v(P, v, gamma, nS, nA).argmax(1)]
    return v, pi, sweeps


def policy_iteration(P, gamma, nS, nA):
    pi = np.full((nS, nA), 1.0 / nA)
    it = 0
    while True:
        it += 1
        v = evaluate_exact(P, pi, gamma, nS)
        new = np.eye(nA)[q_from_v(P, v, gamma, nS, nA).argmax(1)]
        if np.array_equal(new, pi):
            return v, pi, it
        pi = new
