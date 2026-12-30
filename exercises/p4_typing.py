"""
title: Typed Python — generics (PEP 695), protocols and narrowing
week: 0
day: 3
level: medium
time: 30
tags: python, typing, generics, protocol, course
core: no

Use the Python 3.12+ generic syntax (`def f[T](...)`, `class C[T]:`). Run `mypy` on your file as well as the tests.

* `first[T](xs: Sequence[T], default: T | None = None) -> T | None` — the first item, or `default` if empty.
* `Stack[T]` — a generic class: `push(item: T)`, `pop() -> T` (`IndexError` with message `"pop from empty stack"`),
  `peek() -> T | None`, `__len__`, `__bool__`.
* `SupportsDuration` (given) — a Protocol with `duration() -> float`.
* `total_duration(items: Iterable[SupportsDuration]) -> float` — sum of durations.
* `parse_maybe_int(text: str | None) -> int | None` — `None` for `None` or for text that isn't an integer; otherwise
  the int (narrow the `None` case first).
"""

from collections.abc import Iterable, Sequence

from typing import Protocol

def first[T](xs: Sequence[T], default: T | None = None) -> T | None:
    raise NotImplementedError  # TODO: implement


class Stack[T]:
    def __init__(self) -> None:
        raise NotImplementedError  # TODO: implement

    def push(self, item: T) -> None:
        raise NotImplementedError  # TODO: implement

    def pop(self) -> T:
        raise NotImplementedError  # TODO: implement

    def peek(self) -> T | None:
        raise NotImplementedError  # TODO: implement

    def __len__(self) -> int:
        raise NotImplementedError  # TODO: implement

    def __bool__(self) -> bool:
        raise NotImplementedError  # TODO: implement


class SupportsDuration(Protocol):
    def duration(self) -> float: ...

def total_duration(items: Iterable[SupportsDuration]) -> float:
    raise NotImplementedError  # TODO: implement


def parse_maybe_int(text: str | None) -> int | None:
    raise NotImplementedError  # TODO: implement
