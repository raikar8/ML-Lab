import threading
import time

from helpers import key_of, load

m = load(key_of(__file__))

H = "https://docs.example.com"
WEB = {
    f"{H}": [f"{H}/a", f"{H}/b#top", "https://other.com/x", f"{H}/"],
    f"{H}/a": [f"{H}/c/", f"{H}/b"],
    f"{H}/b": [f"{H}/a#frag", f"{H}/d"],
    f"{H}/c": [f"{H}/boom"],
    f"{H}/d": [],
    f"{H}/boom": None,                        # raises
    "https://other.com/x": [f"{H}/secret"],
}


def make_fetch(delay=0.0):
    calls, lock = [], threading.Lock()

    def fetch(url):
        with lock:
            calls.append(url)
        time.sleep(delay)
        links = WEB.get(url, [])
        if links is None:
            raise IOError("500")
        return links
    return fetch, calls


def test_level1_same_host_dedup():
    fetch, calls = make_fetch()
    got = m.crawl(H + "/", fetch)
    assert got == {H, f"{H}/a", f"{H}/b", f"{H}/c", f"{H}/d", f"{H}/boom"}
    assert len(calls) == len(set(calls)) == 6 and "https://other.com/x" not in calls


def test_level2_depth():
    fetch, calls = make_fetch()
    assert m.crawl(H, fetch, max_depth=1) == {H, f"{H}/a", f"{H}/b"}
    assert calls == [H]
    assert m.crawl(H, make_fetch()[0], max_depth=0) == {H}
    assert m.crawl(H, make_fetch()[0], max_depth=2) == {H, f"{H}/a", f"{H}/b", f"{H}/c", f"{H}/d"}


def test_level3_concurrent_faster_and_same():
    wide = {f"{H}": [f"{H}/p{i}" for i in range(16)]}
    wide.update({f"{H}/p{i}": [f"{H}/q{i}"] for i in range(16)})

    def slow(url):
        time.sleep(0.05)
        return wide.get(url, [])
    t0 = time.perf_counter(); seq = m.crawl(H, slow); t_seq = time.perf_counter() - t0
    t0 = time.perf_counter(); par = m.crawl(H, slow, workers=8); t_par = time.perf_counter() - t0
    assert seq == par and len(seq) == 33
    assert t_par < t_seq / 3
    fetch, calls = make_fetch(0.01)
    assert m.crawl(H, fetch, workers=4) == m.crawl(H, make_fetch()[0])
    assert len(calls) == len(set(calls))
