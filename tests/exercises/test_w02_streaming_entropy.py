import sys

import numpy as np

from helpers import key_of, load

m = load(key_of(__file__))


def chunks(z, rng):
    cuts = np.sort(rng.choice(len(z) + 1, size=rng.integers(0, 8), replace=True))
    return np.split(z, cuts)


def test_reference():
    assert np.isclose(m.entropy_reference(np.zeros(8)), np.log(8))
    assert np.isclose(m.entropy_reference([0.0, -np.inf, 0.0]), np.log(2))
    assert np.isclose(m.entropy_reference([1e4, 0.0]), 0.0, atol=1e-12)


def test_matches_reference_any_chunking():
    rng = np.random.default_rng(2)
    for scale in [0.1, 1, 10, 1000, 1e4]:
        z = rng.normal(size=500) * scale
        ref = m.entropy_reference(z)
        for _ in range(10):
            h = m.StreamingEntropy()
            for c in chunks(z, rng):
                h.update(c)
            assert np.isfinite(h.value()) and np.isclose(h.value(), ref, rtol=1e-9, atol=1e-9)


def test_max_arrives_late_and_neg_inf():
    h = m.StreamingEntropy()
    h.update(np.array([]))
    h.update(np.array([-5.0, -np.inf]))
    h.update(np.array([3000.0, 3000.0]))                     # would overflow exp without rescaling
    assert np.isclose(h.value(), np.log(2), atol=1e-12)


def test_constant_memory():
    h = m.StreamingEntropy()
    rng = np.random.default_rng(0)
    h.update(rng.normal(size=10))
    size0 = sum(sys.getsizeof(v) for v in vars(h).values())
    for _ in range(2000):
        h.update(rng.normal(size=10))
    assert sum(sys.getsizeof(v) for v in vars(h).values()) <= size0 + 64
