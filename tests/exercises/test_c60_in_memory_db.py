import random

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_level1_records():
    db = m.InMemoryDB()
    assert db.get(1, "u1", "name") is None
    db.set(1, "u1", "name", "Asha")
    db.set(2, "u1", "city", "Pune")
    assert db.get(3, "u1", "name") == "Asha"
    db.set(4, "u1", "name", "Asha R")
    assert db.get(5, "u1", "name") == "Asha R"
    assert db.delete(6, "u1", "name") is True and db.delete(7, "u1", "name") is False
    assert db.get(8, "u1", "name") is None and db.get(8, "u1", "city") == "Pune"
    assert db.delete(9, "nope", "x") is False


def test_level2_scans():
    db = m.InMemoryDB()
    for f, v in [("b", 2), ("a", 1), ("ab", 3), ("c", 4)]:
        db.set(1, "k", f, v)
    assert db.scan(2, "k") == [("a", 1), ("ab", 3), ("b", 2), ("c", 4)]
    assert db.scan_prefix(2, "k", "a") == [("a", 1), ("ab", 3)]
    assert db.scan(2, "missing") == [] and db.scan_prefix(2, "k", "z") == []
    db.delete(3, "k", "a")
    assert db.scan_prefix(4, "k", "a") == [("ab", 3)]


def test_level3_ttl():
    db = m.InMemoryDB()
    db.set_with_ttl(10, "s", "token", "abc", 5)            # alive for 10 <= t < 15
    assert db.get(14, "s", "token") == "abc" and db.get(15, "s", "token") is None
    db.set_with_ttl(20, "s", "a", 1, 3)
    db.set(20, "s", "b", 2)
    assert db.scan(22, "s") == [("a", 1), ("b", 2)] and db.scan(23, "s") == [("b", 2)]
    assert db.delete(23, "s", "a") is False
    db.set_with_ttl(30, "s", "c", 3, 2)
    db.set(31, "s", "c", 33)                               # plain set clears the TTL
    assert db.get(100, "s", "c") == 33


def test_level4_backup_restore():
    db = m.InMemoryDB()
    db.set(1, "a", "x", 1)
    db.set_with_ttl(2, "b", "y", 2, 10)                     # expires at 12
    db.set_with_ttl(2, "c", "z", 3, 3)                      # expires at 5
    assert db.backup(6) == 2                                # c already expired; b has 6 left
    db.set(7, "a", "x", 100)
    db.delete(8, "b", "y")
    assert db.backup(9) == 1
    db.restore(20, 6)                                       # restore the ts=6 backup at time 20
    assert db.get(20, "a", "x") == 1
    assert db.get(25, "b", "y") == 2 and db.get(26, "b", "y") is None   # re-anchored: 20 + 6
    assert db.get(20, "c", "z") is None
    db.restore(30, 9)
    assert db.get(30, "a", "x") == 100 and db.get(30, "b", "y") is None
    with pytest.raises(ValueError):
        db.restore(40, 0)


def test_random_against_reference():
    rng = random.Random(60)
    db, ref = m.InMemoryDB(), {}                            # ref: (key, field) -> (value, expires)
    ts = 0
    for _ in range(3000):
        ts += rng.randint(0, 2)
        k, f = rng.choice("pq"), rng.choice(["f1", "f2", "g1", "g2"])
        live = lambda kk, ff: (kk, ff) in ref and (ref[(kk, ff)][1] is None or ts < ref[(kk, ff)][1])
        op = rng.random()
        if op < 0.3:
            v = rng.randint(0, 9); db.set(ts, k, f, v); ref[(k, f)] = (v, None)
        elif op < 0.5:
            v, ttl = rng.randint(0, 9), rng.randint(1, 6)
            db.set_with_ttl(ts, k, f, v, ttl); ref[(k, f)] = (v, ts + ttl)
        elif op < 0.65:
            existed = live(k, f)
            assert db.delete(ts, k, f) is existed
            ref.pop((k, f), None) if existed else None
        elif op < 0.85:
            assert db.get(ts, k, f) == (ref[(k, f)][0] if live(k, f) else None)
        else:
            want = sorted((ff, ref[(kk, ff)][0]) for (kk, ff) in ref if kk == k and live(kk, ff) and ff.startswith("f"))
            assert db.scan_prefix(ts, k, "f") == want
