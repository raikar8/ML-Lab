import ast
import inspect
import itertools
import random

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_frames():
    assert list(m.frames(list(range(10)), 4, 3)) == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert list(m.frames([1, 2], 3, 1)) == []
    assert inspect.isgenerator(m.frames([1], 1, 1))
    with pytest.raises(ValueError):
        list(m.frames([1, 2], 0, 1))


def test_batched_is_lazy_and_correct():
    assert list(m.batched(range(7), 3)) == [(0, 1, 2), (3, 4, 5), (6,)]
    assert list(m.batched([], 2)) == []
    assert next(iter(m.batched(itertools.count(), 2))) == (0, 1)      # works on an infinite iterator
    tree = ast.parse(inspect.getsource(m.batched))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "batched" for n in ast.walk(tree))
    with pytest.raises(ValueError):
        list(m.batched([1], 0))


def test_take_and_moving_average():
    assert m.take(itertools.count(5), 3) == [5, 6, 7] and m.take([1], 5) == [1] and m.take([1, 2], 0) == []
    got = list(m.moving_average([1, 2, 3, 4, 5], 2))
    assert got == pytest.approx([1.5, 2.5, 3.5, 4.5])
    assert m.take(m.moving_average(itertools.count(), 3), 2) == pytest.approx([1.0, 2.0])
    rng = random.Random(0)
    xs = [rng.random() for _ in range(200)]
    want = [sum(xs[i - 9:i + 1]) / 10 for i in range(9, 200)]
    assert list(m.moving_average(xs, 10)) == pytest.approx(want)


def test_merge_sorted():
    assert list(m.merge_sorted([1, 4, 9], [2, 3, 10, 11])) == [1, 2, 3, 4, 9, 10, 11]
    assert list(m.merge_sorted([], [1])) == [1] and list(m.merge_sorted([], [])) == []
    evens, odds = itertools.count(0, 2), itertools.count(1, 2)
    assert m.take(m.merge_sorted(evens, odds), 6) == [0, 1, 2, 3, 4, 5]
    rng = random.Random(1)
    for _ in range(100):
        a = sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 8)))
        b = sorted(rng.randint(0, 20) for _ in range(rng.randint(0, 8)))
        assert list(m.merge_sorted(a, b)) == sorted(a + b)
