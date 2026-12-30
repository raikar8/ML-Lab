import math
import time

from helpers import key_of, load

m = load(key_of(__file__))


def test_closures():
    s = m.make_scaler(20)
    assert math.isclose(s(1.0), 10.0) and math.isclose(m.make_scaler(0)(3.0), 3.0)
    assert s.__closure__ is not None                       # it really is a closure
    a, b = m.make_counter(), m.make_counter()
    assert [a(), a(), a()] == [1, 2, 3] and b() == 1      # independent counters


def test_rank_runs():
    runs = [{"name": "c", "loss": 0.29, "minutes": 15}, {"name": "a", "loss": 0.31, "minutes": 12},
            {"name": "b", "loss": 0.29, "minutes": 15}, {"name": "d", "loss": 0.29, "minutes": 9}]
    assert m.rank_runs(runs) == ["d", "b", "c", "a"]


def test_count_paths_fast():
    assert m.count_paths(1, 1) == 1 and m.count_paths(2, 2) == 2 and m.count_paths(3, 3) == 6
    t0 = time.perf_counter()
    assert m.count_paths(60, 60) == math.comb(118, 59)
    assert time.perf_counter() - t0 < 1.0


def test_flatten_deep():
    assert m.flatten([1, [2, (3, [4])], [], 5]) == [1, 2, 3, 4, 5]
    deep = [0]
    for i in range(1, 5000):
        deep = [deep, i]
    assert m.flatten(deep) == list(range(5000))
