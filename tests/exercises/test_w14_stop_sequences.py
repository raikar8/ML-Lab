import random
import time

from helpers import key_of, load

m = load(key_of(__file__))


def run(stops, chunks):
    d = m.StopDetector(stops)
    out, stopped = [], False
    for c in chunks:
        e, stopped = d.feed(c)
        out.append(e)
    out.append(d.flush())
    return "".join(out), stopped, d


def expected(text, stops):
    idx = [text.find(s) for s in stops if s and s in text]
    return (text[:min(idx)], True) if idx else (text, False)


def test_examples():
    d = m.StopDetector(["</s>", "\nUser:"])
    assert d.feed("Hello wor") == ("Hello wor", False)
    assert d.feed("ld</") == ("ld", False)                         # "</" held back
    assert d.feed("p> ok\nUs") == ("</p> ok", False)                # not a stop after all; "\nUs" held
    assert d.feed("er: hi") == ("", True)
    assert d.feed("more") == ("", True) and d.flush() == ""
    d = m.StopDetector(["STOP"])
    assert d.feed("abcST") == ("abc", False) and d.flush() == "ST"


def test_never_leaks_any_prefix_of_a_stop():
    d = m.StopDetector(["<|end|>"])
    shown = ""
    for ch in "answer<|end|>tail":
        e, _ = d.feed(ch)
        shown += e
        assert "<" not in shown
    assert shown == "answer"


def test_random_chunkings():
    rng = random.Random(14)
    alphabet = "ab<>/"
    for _ in range(400):
        stops = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 3))] + [""]
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        cuts = sorted(rng.sample(range(len(text) + 1), min(len(text) + 1, rng.randint(0, 6))))
        chunks = [text[a:b] for a, b in zip([0] + cuts, cuts + [len(text)])]
        got, stopped, _ = run(stops, chunks)
        assert (got, stopped) == expected(text, stops), (stops, chunks)


def test_streams_early_and_fast():
    d = m.StopDetector(["<|im_end|>"])
    t0 = time.perf_counter()
    total = 0
    for _ in range(50_000):
        e, _ = d.feed("tokens ")
        total += len(e)
    assert total == 50_000 * 7 and time.perf_counter() - t0 < 2.0   # nothing held back, no O(total) rescans
