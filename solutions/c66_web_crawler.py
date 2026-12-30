"""
title: Web crawler in 3 levels (BFS on one host → depth limit → concurrent with a thread pool)
pattern: Practical build (multi-level)
level: hard
time: 45
frequency: high
week: 2
day: 5
tags: design, multi-level, bfs, concurrency, threads, futures, urls
complexity: O(V + E) fetches/edges; wall time ≈ (V / workers) × fetch latency once concurrent
hint: Normalise before deduplicating: drop the #fragment and a trailing slash, compare hostnames with urllib.parse.
hint: Level 3: a ThreadPoolExecutor and a set of in-flight futures. Only the main thread touches `seen`, so no lock is needed; use concurrent.futures.wait(..., return_when=FIRST_COMPLETED).
hint: Each future carries its URL and depth: submit(fetch, url) and remember {future: (url, depth)}.
follow-up: Where would you put a lock if workers added to `seen` themselves? What about asyncio instead of threads?
follow-up: Make it polite: at most k concurrent requests per host and a crawl delay (per-host semaphores / token buckets).
follow-up: Distribute it over 100 machines (partition URLs by hash(host); a shared frontier queue; dedupe with a Bloom filter).

Reported in 2025–26 at Anthropic (live coding, usually ending with concurrency) and OpenAI ("multithreaded crawler").
`fetch(url)` returns the list of links found on that page (absolute URLs); it may be slow, it may raise an exception
(treat that page as having no links).

**Level 1.** `crawl(start, fetch)` → the set of URLs reachable from `start` whose hostname equals `start`'s hostname,
including `start`. Fetch each URL at most once. URLs that differ only by a `#fragment` or a trailing `/` are the same.
Return normalised URLs (no fragment, no trailing slash except none).

**Level 2.** `crawl(start, fetch, max_depth=None)` — only follow links up to `max_depth` hops from `start`
(`start` is depth 0; pages at depth `max_depth` are included but not fetched).

**Level 3.** `crawl(start, fetch, max_depth=None, workers=1)` — with `workers > 1`, fetch concurrently with a thread
pool. Results must match the sequential crawl; with slow fetches, wall time must drop roughly by the worker count.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.parse import urldefrag, urlparse


def normalise(url: str) -> str:
    url = urldefrag(url)[0]
    return url[:-1] if url.endswith("/") else url


def safe_fetch(fetch, url):
    try:
        return list(fetch(url))
    except Exception:
        return []


def crawl(start, fetch, max_depth=None, workers=1) -> set:
    start = normalise(start)
    host = urlparse(start).hostname
    seen = {start}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        running = {}
        if max_depth is None or max_depth > 0:
            running[pool.submit(safe_fetch, fetch, start)] = 0
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                depth = running.pop(fut)
                for link in fut.result():
                    u = normalise(link)
                    if u in seen or urlparse(u).hostname != host:
                        continue
                    seen.add(u)
                    if max_depth is None or depth + 1 < max_depth:
                        running[pool.submit(safe_fetch, fetch, u)] = depth + 1
    return seen
