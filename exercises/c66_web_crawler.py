"""
Web crawler in 3 levels (BFS on one host → depth limit → concurrent with a thread pool)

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
    raise NotImplementedError  # TODO: implement


def safe_fetch(fetch, url):
    raise NotImplementedError  # TODO: implement


def crawl(start, fetch, max_depth=None, workers=1) -> set:
    raise NotImplementedError  # TODO: implement
