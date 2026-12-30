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
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)
    wrapper.calls = 0
    return wrapper


def timed(clock):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                wrapper.durations.append(clock() - t0)
        wrapper.durations = []
        return wrapper
    return decorator


def retry(times: int, exceptions: tuple):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorator


class Registry:
    def __init__(self):
        self._items = {}

    def register(self, name: str):
        def decorator(fn):
            self._items[name] = fn
            return fn
        return decorator

    def get(self, name: str):
        return self._items[name]


_MISSING = object()


@contextmanager
def temporarily(obj, **attrs):
    old = {k: getattr(obj, k, _MISSING) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield obj
    finally:
        for k, v in old.items():
            if v is _MISSING:
                delattr(obj, k)
            else:
                setattr(obj, k, v)


class Stopwatch:
    def __init__(self, clock):
        self.clock = clock
        self.elapsed = None

    def __enter__(self):
        self.t0 = self.clock()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = self.clock() - self.t0
        return False
