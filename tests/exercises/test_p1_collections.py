import random
import time

from helpers import key_of, load

m = load(key_of(__file__))


def test_word_counts_and_top_k():
    assert m.word_counts("The cat. the HAT!") == {"the": 2, "cat": 1, "hat": 1}
    assert m.word_counts("  ... ") == {}
    assert m.top_k({"a": 2, "b": 3, "c": 2}, 2) == [("b", 3), ("a", 2)]
    assert m.top_k({"a": 1}, 5) == [("a", 1)]


def test_dedupe_keeps_order_and_is_fast():
    assert m.dedupe([3, 1, 3, 2, 1]) == [3, 1, 2] and m.dedupe([]) == []
    assert m.dedupe(list("banana")) == ["b", "a", "n"]
    big = list(range(20000)) * 2
    t0 = time.perf_counter()
    assert m.dedupe(big) == list(range(20000))
    assert time.perf_counter() - t0 < 1.0, "use a set for 'seen' — checking a list is O(n) per item"


def test_group_and_invert():
    assert m.group_by_length(["ab", "c", "de"]) == {2: ["ab", "de"], 1: ["c"]}
    assert m.invert({"a": 1, "b": 2, "c": 1}) == {1: ["a", "c"], 2: ["b"]}
    assert list(m.invert({"x": 9, "y": 1, "z": 9})) == [9, 1]


def test_common_items():
    assert m.common_items([3, 1, 2, 2], [2, 3, 5]) == [2, 3]
    rng = random.Random(1)
    for _ in range(100):
        a = [rng.randint(0, 9) for _ in range(rng.randint(0, 8))]
        b = [rng.randint(0, 9) for _ in range(rng.randint(0, 8))]
        assert m.common_items(a, b) == sorted({x for x in a if x in b})
