import copy
import random
import time

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_parts_1_to_4():
    s = m.SnapshotStore()
    s.put("a", 1); s.put("b", 2)
    assert s.get("a") == 1 and s.delete("b") is True and s.delete("b") is False and s.get("b") is None
    s0 = s.snapshot()
    s.put("a", 10); s.put("c", 3)
    s1 = s.snapshot()
    s.delete("a")
    assert s.get_at("a", s0) == 1 and s.get_at("a", s1) == 10 and s.get("a") is None
    assert s.get_at("c", s0) is None and s.get_at("c", s1) == 3
    with pytest.raises(KeyError):
        s.get_at("a", 99)
    assert s.diff(s0, s1) == {"a": (1, 10), "c": (None, 3)}
    s.rollback(s0)
    assert s.get("a") == 1 and s.get("c") is None
    s2 = s.snapshot()
    assert s2 > s1 and s.get_at("a", s1) == 10                 # old snapshots still valid
    assert s.diff(s1, s2) == {"a": (10, 1), "c": (3, None)}


def test_random_against_copies():
    rng = random.Random(62)
    s, cur, snaps = m.SnapshotStore(), {}, []
    for _ in range(3000):
        op, k = rng.random(), rng.choice("abcdef")
        if op < 0.35:
            v = rng.randint(0, 5); s.put(k, v); cur[k] = v
        elif op < 0.5:
            assert s.delete(k) is (k in cur); cur.pop(k, None)
        elif op < 0.6:
            assert s.snapshot() == len(snaps); snaps.append(copy.copy(cur))
        elif op < 0.65 and snaps:
            i = rng.randrange(len(snaps)); s.rollback(i); cur = copy.copy(snaps[i])
        elif op < 0.75 and len(snaps) >= 2:
            i, j = rng.randrange(len(snaps)), rng.randrange(len(snaps))
            want = {x: (snaps[i].get(x), snaps[j].get(x)) for x in "abcdef" if snaps[i].get(x) != snaps[j].get(x)}
            assert s.diff(i, j) == want
        else:
            assert s.get(k) == cur.get(k)
            if snaps:
                i = rng.randrange(len(snaps)); assert s.get_at(k, i) == snaps[i].get(k)


def test_snapshot_is_constant_time():
    s = m.SnapshotStore()
    for i in range(100_000):
        s.put(i, i)
    t0 = time.perf_counter()
    for _ in range(20_000):
        s.snapshot()
    assert time.perf_counter() - t0 < 0.5                       # copying 100k keys each time would take minutes
