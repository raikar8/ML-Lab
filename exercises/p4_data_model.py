"""
title: The data model — aliasing, copies, snapshots and slots
week: 0
day: 1
level: medium
time: 35
tags: python, data-model, memory, copy, course
core: yes

* `append_copy(xs, item)` — return a **new** list with `item` appended; `xs` must be unchanged.
* `make_grid(rows, cols, fill=0)` — a list of `rows` **independent** lists (changing one row never changes another).
* `BestTracker` — keeps a snapshot of the best (lowest-loss) state seen. `update(loss, state)` stores a **deep copy** of
  `state` (a dict that may contain lists and nested dicts) when `loss` is lower than every earlier loss and returns
  True, else returns False. Properties `best_loss` (`inf` initially) and `best_state` (`None` initially). Later changes
  to the caller's `state` must not affect the snapshot.
* `Point(x, y)` — a small class using `__slots__ = ("x", "y")` (no instance `__dict__`); `__eq__` and `__repr__`
  (`Point(1, 2)`). Assigning an attribute that isn't in the slots must raise `AttributeError`.
* `count_shared(a, b)` — how many positions `i` have `a[i] is b[i]` (the same object, not just equal).
"""

import copy

import math

def append_copy(xs: list, item) -> list:
    raise NotImplementedError  # TODO: implement


def make_grid(rows: int, cols: int, fill=0) -> list[list]:
    raise NotImplementedError  # TODO: implement


class BestTracker:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def update(self, loss: float, state: dict) -> bool:
        raise NotImplementedError  # TODO: implement

    @property
    def best_loss(self) -> float:
        raise NotImplementedError  # TODO: implement

    @property
    def best_state(self):
        raise NotImplementedError  # TODO: implement


class Point:
    __slots__ = ("x", "y")
    def __init__(self, x, y):
        raise NotImplementedError  # TODO: implement

    def __eq__(self, other):
        raise NotImplementedError  # TODO: implement

    def __hash__(self):
        raise NotImplementedError  # TODO: implement

    def __repr__(self):
        raise NotImplementedError  # TODO: implement


def count_shared(a: list, b: list) -> int:
    raise NotImplementedError  # TODO: implement
