import json

from helpers import key_of, load

m = load(key_of(__file__))


def drain(it):
    return list(it)


def check_resume_everywhere(make):
    full = drain(make())
    for cut in range(len(full) + 1):
        a = make()
        head = [next(a) for _ in range(cut)]
        state = json.loads(json.dumps(a.get_state()))          # must be JSON-serialisable
        b = make()
        b.set_state(state)
        assert head + drain(b) == full, cut


def test_level1():
    it = m.ResumableIterator([1, 2, 3])
    assert iter(it) is it and drain(it) == [1, 2, 3]
    check_resume_everywhere(lambda: m.ResumableIterator(list("abcde")))


def test_level2_shards_and_state_has_no_items():
    shards = [[1, 2], [], [3], [], [], [4, 5, 6]]
    assert drain(m.ShardedIterator(shards)) == [1, 2, 3, 4, 5, 6]
    check_resume_everywhere(lambda: m.ShardedIterator(shards))
    it = m.ShardedIterator([["secret"] * 3])
    next(it)
    assert "secret" not in json.dumps(it.get_state())
    assert drain(m.ShardedIterator([[], []])) == []


def test_level3_shuffle_deterministic_per_epoch():
    items = list(range(20))
    out = drain(m.ShuffledIterator(items, seed=7, epochs=3))
    e0, e1, e2 = out[:20], out[20:40], out[40:]
    assert sorted(e0) == sorted(e1) == sorted(e2) == items
    assert e0 != items and e0 != e1 != e2
    assert drain(m.ShuffledIterator(items, seed=7, epochs=3)) == out
    assert drain(m.ShuffledIterator(items, seed=8, epochs=3)) != out
    check_resume_everywhere(lambda: m.ShuffledIterator(items, seed=7, epochs=3))
    it = m.ShuffledIterator(items, seed=7, epochs=1)
    assert len(json.dumps(it.get_state())) < 60                 # no permutation stored


def test_level4_batches():
    items = list(range(10))
    batches = drain(m.BatchLoader(items, 4, seed=1, epochs=2))
    assert [len(b) for b in batches] == [4, 4, 2, 4, 4, 2]       # never mixes epochs
    assert sorted(sum(batches[:3], [])) == items and sorted(sum(batches[3:], [])) == items
    flat = drain(m.ShuffledIterator(items, seed=1, epochs=2))
    assert sum(batches, []) == flat
    assert [len(b) for b in drain(m.BatchLoader(items, 4, seed=1, epochs=2, drop_last=True))] == [4, 4, 4, 4]
    check_resume_everywhere(lambda: m.BatchLoader(items, 3, seed=5, epochs=3))
    check_resume_everywhere(lambda: m.BatchLoader(items, 3, seed=5, epochs=3, drop_last=True))
