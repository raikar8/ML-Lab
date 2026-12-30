import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

from tiny_rl.envs import GridMDP


def test_chain_closed_form():
    # 2-state chain: s0 -> s1 (reward 0), s1 -> terminal (reward 1); v1 = 1, v0 = gamma
    P = {0: {0: [(1.0, 1, 0.0, False)]}, 1: {0: [(1.0, 1, 1.0, True)]}}
    pi = np.ones((2, 1))
    v = m.evaluate_exact(P, pi, 0.9, 2)
    assert np.allclose(v, [0.9, 1.0])


def test_exact_equals_iterative_on_slippery_grid():
    g = GridMDP(4, 4, holes=(5, 7, 11, 12), slip=2 / 3)
    pi = np.full((g.nS, 4), 0.25)
    assert np.allclose(m.evaluate_exact(g.P, pi, 0.95, g.nS), m.evaluate_iterative(g.P, pi, 0.95, g.nS), atol=1e-8)


def test_value_and_policy_iteration_agree():
    g = GridMDP(4, 4, holes=(5, 7, 11, 12), slip=2 / 3)
    v1, pi1, sweeps = m.value_iteration(g.P, 0.95, g.nS, 4)
    v2, pi2, iters = m.policy_iteration(g.P, 0.95, g.nS, 4)
    assert np.allclose(v1, v2, atol=1e-6) and iters < sweeps
    q = m.q_from_v(g.P, v1, 0.95, g.nS, 4)
    assert np.allclose(v1, q.max(1), atol=1e-8)                      # Bellman optimality holds
    det = GridMDP(4, 4)                                               # no slip, no holes: shortest path, 6 moves
    v, pi, _ = m.value_iteration(det.P, 0.9, det.nS, 4)
    assert np.isclose(v[0], 0.9 ** 5)
