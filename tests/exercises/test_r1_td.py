import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

from tiny_rl.envs import CliffWalking


def test_importance_sampling():
    G, rho = [1.0, 2.0, 3.0], [0.5, 2.0, 0.0]
    assert m.ordinary_is(G, rho) == pytest.approx((0.5 + 4.0) / 3)
    assert m.weighted_is(G, rho) == pytest.approx(4.5 / 2.5)
    assert m.weighted_is([5.0], [0.0]) == 0.0


def test_cliff_paths_differ():
    Qq, ret_q = m.q_learning(CliffWalking(), 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
    Qs, ret_s = m.sarsa(CliffWalking(), 500, 0.5, 1.0, 0.1, np.random.default_rng(1))
    path_q, path_s = CliffWalking.greedy_path(Qq), CliffWalking.greedy_path(Qs)
    assert path_q[-1] == 47 and path_s[-1] == 47
    assert len(path_q) - 1 == 13                                   # optimal: straight along the cliff edge
    assert len(path_s) > len(path_q)                               # SARSA keeps a safer distance
    assert np.mean(ret_s[-100:]) > np.mean(ret_q[-100:])           # …and earns more while exploring
    row2_q = sum(1 for s in path_q if s // 12 == 2)
    assert row2_q >= 10
