import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

from tiny_rl.envs import BernoulliBandit


def test_update_and_rules():
    Q, N = np.zeros(3), np.zeros(3)
    for r in (1.0, 0.0, 1.0, 1.0):
        m.update_mean(Q, N, 1, r)
    assert N[1] == 4 and Q[1] == 0.75
    rng = np.random.default_rng(0)
    assert m.epsilon_greedy(np.array([0.1, 0.9, 0.3]), 0.0, rng) == 1
    picks = [m.epsilon_greedy(np.array([0.1, 0.9, 0.3]), 1.0, rng) for _ in range(300)]
    assert set(picks) == {0, 1, 2}
    assert m.ucb(np.array([0.5, 0.0, 0.2]), np.array([3, 0, 1]), 4) == 1
    assert m.ucb(np.array([0.5, 0.4]), np.array([100, 1]), 101) == 1         # rarely tried arm gets the bonus
    assert m.thompson(np.array([90, 0]), np.array([10, 0]), rng) in (0, 1)


def test_regret_ordering():
    probs = [0.2, 0.45, 0.5, 0.55, 0.7]
    finals = {k: [] for k in ("eps", "ucb", "thompson")}
    for seed in range(8):
        for method in finals:
            rng = np.random.default_rng(seed)
            reg = m.run(BernoulliBandit(probs, np.random.default_rng(100 + seed)), method, 2000, rng)
            assert reg.shape == (2000,) and np.all(np.diff(reg) >= -1e-12)
            finals[method].append(reg[-1])
    mean = {k: np.mean(v) for k, v in finals.items()}
    assert mean["thompson"] < mean["eps"]
    rng = np.random.default_rng(0)
    reg = m.run(BernoulliBandit(probs, np.random.default_rng(1)), "ucb", 4000, rng)
    assert reg[-1] - reg[1999] < reg[1999]          # UCB's regret grows sub-linearly (second half < first half)
