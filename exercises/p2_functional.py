"""
title: Functions as values — closures, sort keys, memoisation and recursion
week: 0
day: 5
level: medium
time: 40
tags: python, closures, functools, recursion, sorting, course
core: yes

* `make_scaler(gain_db)` — return a function `f(x) = x * 10 ** (gain_db / 20)` (a closure).
* `make_counter()` — return a function that returns 1, 2, 3, … on successive calls (use `nonlocal`).
* `rank_runs(runs)` — `runs` is a list of dicts with `name`, `loss`, `minutes`. Return the names sorted by loss
  ascending, then minutes ascending, then name.
* `count_paths(rows, cols)` — number of monotone paths (right/down moves only) from the top-left to the bottom-right of
  a grid with `rows × cols` cells, using a memoised recursive helper (`functools.cache`). Must be fast for 60 × 60.
* `flatten(nested)` — flatten arbitrarily nested lists/tuples into one list. Write it **iteratively** with an explicit
  stack (it must handle nesting 5,000 levels deep, which plain recursion can't).
"""

from functools import cache

def make_scaler(gain_db: float):
    raise NotImplementedError  # TODO: implement


def make_counter():
    raise NotImplementedError  # TODO: implement


def rank_runs(runs: list[dict]) -> list[str]:
    raise NotImplementedError  # TODO: implement


def count_paths(rows: int, cols: int) -> int:
    raise NotImplementedError  # TODO: implement


def flatten(nested) -> list:
    raise NotImplementedError  # TODO: implement
