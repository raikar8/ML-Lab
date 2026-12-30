import math

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_append_copy_and_grid():
    xs = [1, 2]
    ys = m.append_copy(xs, 3)
    assert ys == [1, 2, 3] and xs == [1, 2] and ys is not xs
    g = m.make_grid(3, 2)
    g[0][0] = 9
    assert g == [[9, 0], [0, 0], [0, 0]]


def test_best_tracker_deep_snapshot():
    t = m.BestTracker()
    assert t.best_loss == math.inf and t.best_state is None
    state = {"w": [1.0, 2.0], "opt": {"step": 1, "m": [0.1]}}
    assert t.update(0.5, state)
    state["w"][0] = 99.0
    state["opt"]["m"].append(7)
    assert t.best_state == {"w": [1.0, 2.0], "opt": {"step": 1, "m": [0.1]}}
    assert not t.update(0.6, state) and t.best_loss == 0.5
    assert t.update(0.4, state) and t.best_state["w"][0] == 99.0


def test_point_slots():
    p = m.Point(1, 2)
    assert repr(p) == "Point(1, 2)" and p == m.Point(1, 2) and p != m.Point(2, 1)
    assert not hasattr(p, "__dict__")
    with pytest.raises(AttributeError):
        p.z = 3


def test_count_shared():
    inner = [0]
    a = [inner, [0], 5]
    b = [inner, [0], 5]
    assert m.count_shared(a, b) == 2           # the same inner list, and the cached small int 5
    assert m.count_shared(a, list(a)) == 3 and m.count_shared([[1]], [[1]]) == 0
