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
    raise NotImplementedError  # TODO: implement


def batched(iterable, n: int):
    raise NotImplementedError  # TODO: implement


def take(iterable, n: int) -> list:
    raise NotImplementedError  # TODO: implement


def moving_average(iterable, window: int):
    raise NotImplementedError  # TODO: implement


def merge_sorted(a, b):
    raise NotImplementedError  # TODO: implement
