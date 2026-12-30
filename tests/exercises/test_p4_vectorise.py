import ast
import inspect
import time

import numpy as np

from helpers import key_of, load

m = load(key_of(__file__))
rng = np.random.default_rng(0)


def no_loops(fn):
    tree = ast.parse(inspect.getsource(fn))
    bad = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)
    assert not any(isinstance(n, bad) for n in ast.walk(tree)), f"{fn.__name__}: vectorise, no Python loops"


def faster(fast, slow, *args, factor=10):
    t0 = time.perf_counter(); slow(*args); ts = time.perf_counter() - t0
    t0 = time.perf_counter(); fast(*args); tf = time.perf_counter() - t0
    assert ts / max(tf, 1e-9) > factor, f"only {ts / max(tf, 1e-9):.1f}x faster"


def ref_energy(x, frame, hop):
    out = []
    i = 0
    while i + frame <= len(x):
        out.append(sum(v * v for v in x[i:i + frame]) / frame)
        i += hop
    return np.array(out)


def test_frame_energy():
    x = rng.normal(size=20000)
    np.testing.assert_allclose(m.frame_energy(x, 400, 160), ref_energy(x, 400, 160), rtol=1e-10)
    assert m.frame_energy(x[:10], 400, 160).shape == (0,)
    no_loops(m.frame_energy)
    faster(m.frame_energy, ref_energy, x, 400, 160)


def test_moving_average():
    x = rng.normal(size=5000)
    ref = lambda x, k: np.array([x[i:i + k].mean() for i in range(len(x) - k + 1)])
    np.testing.assert_allclose(m.moving_average(x, 25), ref(x, 25), atol=1e-10)
    no_loops(m.moving_average)
    faster(m.moving_average, ref, x, 25)


def test_pairwise_and_normalise():
    a, b = rng.normal(size=(200, 16)), rng.normal(size=(150, 16))
    ref = lambda a, b: np.array([[((p - q) ** 2).sum() for q in b] for p in a])
    np.testing.assert_allclose(m.pairwise_sq_dists(a, b), ref(a, b), atol=1e-9)
    assert (m.pairwise_sq_dists(a, a).diagonal() >= 0).all()
    no_loops(m.pairwise_sq_dists)
    faster(m.pairwise_sq_dists, ref, a, b)
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    np.testing.assert_allclose(m.normalise_rows(x), [[0.6, 0.8], [0.0, 0.0]])
    no_loops(m.normalise_rows)
