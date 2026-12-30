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
    return xs + [item]


def make_grid(rows: int, cols: int, fill=0) -> list[list]:
    return [[fill] * cols for _ in range(rows)]


class BestTracker:
    def __init__(self):
        self._best_loss = math.inf
        self._best_state = None

    def update(self, loss: float, state: dict) -> bool:
        if loss < self._best_loss:
            self._best_loss = loss
            self._best_state = copy.deepcopy(state)
            return True
        return False

    @property
    def best_loss(self) -> float:
        return self._best_loss

    @property
    def best_state(self):
        return self._best_state


class Point:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __eq__(self, other):
        if not isinstance(other, Point):
            return NotImplemented
        return (self.x, self.y) == (other.x, other.y)

    def __hash__(self):
        return hash((self.x, self.y))

    def __repr__(self):
        return f"Point({self.x!r}, {self.y!r})"


def count_shared(a: list, b: list) -> int:
    return sum(1 for x, y in zip(a, b) if x is y)
