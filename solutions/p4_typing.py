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
    return xs[0] if xs else default


class Stack[T]:
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        if not self._items:
            raise IndexError("pop from empty stack")
        return self._items.pop()

    def peek(self) -> T | None:
        return self._items[-1] if self._items else None

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)


# given
class SupportsDuration(Protocol):
    def duration(self) -> float: ...


def total_duration(items: Iterable[SupportsDuration]) -> float:
    return sum(item.duration() for item in items)


def parse_maybe_int(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None
