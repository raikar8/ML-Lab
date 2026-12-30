"""
title: Iteration — generators for frames, batches and streams
week: 0
day: 4
level: medium
time: 40
tags: python, generators, iterators, itertools, course
core: yes

All of these must be **lazy**: they must work on infinite iterators and never build the whole input as a list.

* `frames(signal, size, hop)` — yield successive slices `signal[i:i+size]` for i = 0, hop, 2·hop, … while a full frame
  fits. `ValueError` if size or hop < 1. (`signal` is a list; slicing is fine here.)
* `batched(iterable, n)` — yield tuples of n items; the last may be shorter. Implement it yourself (don't use
  `itertools.batched`). `ValueError` if n < 1.
* `take(iterable, n)` — a list of the first n items (fewer if the iterable is shorter).
* `moving_average(iterable, window)` — yield the mean of each full window of the last `window` items (use
  `collections.deque(maxlen=window)` and a running sum).
* `merge_sorted(a, b)` — merge two sorted iterables into one sorted stream (yield items; ties take from `a` first).
"""
from collections import deque


def frames(signal, size: int, hop: int):
    if size < 1 or hop < 1:
        raise ValueError("size and hop must be >= 1")
    start = 0
    while start + size <= len(signal):
        yield signal[start:start + size]
        start += hop


def batched(iterable, n: int):
    if n < 1:
        raise ValueError("n must be >= 1")
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield tuple(batch)
            batch = []
    if batch:
        yield tuple(batch)


def take(iterable, n: int) -> list:
    out = []
    if n <= 0:
        return out
    for item in iterable:
        out.append(item)
        if len(out) == n:
            break
    return out


def moving_average(iterable, window: int):
    buf: deque = deque(maxlen=window)
    total = 0.0
    for x in iterable:
        if len(buf) == window:
            total -= buf[0]
        buf.append(x)
        total += x
        if len(buf) == window:
            yield total / window


def merge_sorted(a, b):
    ia, ib = iter(a), iter(b)
    sentinel = object()
    x, y = next(ia, sentinel), next(ib, sentinel)
    while x is not sentinel and y is not sentinel:
        if y < x:
            yield y
            y = next(ib, sentinel)
        else:
            yield x
            x = next(ia, sentinel)
    while x is not sentinel:
        yield x
        x = next(ia, sentinel)
    while y is not sentinel:
        yield y
        y = next(ib, sentinel)
