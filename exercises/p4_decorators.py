"""
title: Decorators and context managers from scratch
week: 0
day: 2
level: medium
time: 45
tags: python, decorators, context-managers, functools, course
core: yes

* `count_calls(fn)` — decorator; the wrapper has an attribute `calls` counting how many times it was called. Keep
  `__name__` and `__doc__` (`functools.wraps`).
* `timed(clock)` — decorator **factory**: `@timed(clock)` records the duration of each call (using the injected
  `clock()` function, e.g. `time.perf_counter`) in a list attribute `durations` on the wrapper, and returns the
  result. The duration is recorded even if the call raises.
* `retry(times, exceptions)` — decorator factory: retry on the listed exceptions, up to `times` attempts in total; re-raise
  the last error.
* `Registry` — `register(name)` is a decorator storing the function under `name` and returning it **unchanged**;
  `get(name)`; `KeyError` for unknown names.
* `temporarily(obj, **attrs)` — a context manager (use `contextlib.contextmanager`) that sets attributes on `obj` for
  the duration of the block and restores the old values afterwards — **even if the block raises**. Attributes that
  didn't exist before are deleted afterwards.
* `Stopwatch(clock)` — a class-based context manager: `__enter__` returns self; on exit it sets `elapsed`. Must not
  swallow exceptions.
"""

import functools

from contextlib import contextmanager

def count_calls(fn):
    raise NotImplementedError  # TODO: implement


def timed(clock):
    raise NotImplementedError  # TODO: implement


def retry(times: int, exceptions: tuple):
    raise NotImplementedError  # TODO: implement


class Registry:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def register(self, name: str):
        raise NotImplementedError  # TODO: implement

    def get(self, name: str):
        raise NotImplementedError  # TODO: implement


_MISSING = object()

@contextmanager
def temporarily(obj, **attrs):
    raise NotImplementedError  # TODO: implement


class Stopwatch:
    def __init__(self, clock):
        raise NotImplementedError  # TODO: implement

    def __enter__(self):
        raise NotImplementedError  # TODO: implement

    def __exit__(self, exc_type, exc, tb):
        raise NotImplementedError  # TODO: implement
