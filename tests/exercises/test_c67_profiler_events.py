from helpers import key_of, load

m = load(key_of(__file__))


def test_level1_basic_and_order():
    samples = [(0, ["main"]), (1, ["main", "a", "b"]), (2, ["main", "a"]), (3, ["main", "c"]), (4, [])]
    assert m.trace_events(samples) == [
        ("start", 0, "main"),
        ("start", 1, "a"), ("start", 1, "b"),
        ("end", 2, "b"),
        ("end", 3, "a"), ("start", 3, "c"),
        ("end", 4, "c"), ("end", 4, "main"),
    ]


def test_level1_identity_by_position_and_recursion():
    samples = [(0, ["m", "f"]), (1, ["m", "f", "f"]), (2, ["m", "g", "f"]), (3, ["m", "g", "f"])]
    ev = m.trace_events(samples)
    assert ev == [
        ("start", 0, "m"), ("start", 0, "f"),
        ("start", 1, "f"),
        ("end", 2, "f"), ("end", 2, "f"), ("start", 2, "g"), ("start", 2, "f"),
        ("end", 3, "f"), ("end", 3, "g"), ("end", 3, "m"),
    ]
    assert m.trace_events([]) == []
    starts = sum(e[0] == "start" for e in ev); ends = sum(e[0] == "end" for e in ev)
    assert starts == ends


def test_level2_noise_filter():
    samples = [(0, ["m"]), (1, ["m", "blip", "x"]), (2, ["m", "a"]), (3, ["m", "a"]), (4, ["m"])]
    assert m.trace_events(samples, min_samples=2) == [
        ("start", 0, "m"), ("start", 2, "a"), ("end", 4, "a"), ("end", 4, "m"),
    ]
    assert m.trace_events(samples, min_samples=1) == m.trace_events(samples)


def test_level3_self_time():
    samples = [(0, ["m"]), (2, ["m", "a"]), (5, ["m", "a", "b"]), (6, ["m"]), (10, ["m"])]
    assert m.self_time(samples) == {"m": 2 + 4, "a": 3, "b": 1}
    assert m.self_time([(0, [])]) == {}
