"""
title: Concurrency — thread pools, asyncio TaskGroup, limits and timeouts
week: 0
day: 4
level: medium
time: 45
tags: python, concurrency, asyncio, threads, course
core: yes

* `fetch_all_threads(fn, items, workers)` — run `fn(item)` for every item in a `ThreadPoolExecutor`; return results in
  input order. (The tests use a function that sleeps, i.e. I/O-bound work, so threads overlap.)
* `async gather_limited(coros_fns, limit)` — `coros_fns` is a list of zero-argument **async functions**. Run them all
  concurrently using `asyncio.TaskGroup`, but never more than `limit` at the same time (use `asyncio.Semaphore`).
  Return results in input order.
* `async with_timeout(coro_fn, seconds, default)` — await `coro_fn()`; if it takes longer than `seconds`, return
  `default` (use `asyncio.timeout` or `asyncio.wait_for`).
* `async run_blocking(fn, *args)` — run a blocking function without freezing the event loop (`asyncio.to_thread`).
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor


def fetch_all_threads(fn, items, workers: int = 8) -> list:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


async def gather_limited(coro_fns, limit: int) -> list:
    sem = asyncio.Semaphore(limit)
    results = [None] * len(coro_fns)

    async def run(i, fn):
        async with sem:
            results[i] = await fn()

    async with asyncio.TaskGroup() as tg:
        for i, fn in enumerate(coro_fns):
            tg.create_task(run(i, fn))
    return results


async def with_timeout(coro_fn, seconds: float, default=None):
    try:
        return await asyncio.wait_for(coro_fn(), timeout=seconds)
    except TimeoutError:
        return default


async def run_blocking(fn, *args):
    return await asyncio.to_thread(fn, *args)
