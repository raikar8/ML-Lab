"""
title: Special methods, dataclasses and enums — a Ratio type, a frozen config and a split enum
week: 0
day: 4
level: medium
time: 45
tags: python, oop, dunder, dataclasses, enum, course
core: yes

**`Ratio(num, den)`** — an exact fraction, always stored in lowest terms with a positive denominator
(`Ratio(2, -4)` → `Ratio(-1, 2)`); `ZeroDivisionError` if `den == 0`. Don't use `fractions.Fraction`.
* `__repr__` → `Ratio(-1, 2)`; `__str__` → `-1/2` (or just `3` when the denominator is 1);
* `+`, `-`, `*` with another Ratio **or an int** (both orders: `1 + Ratio(1, 2)` works); unsupported types must return
  `NotImplemented` so Python raises `TypeError`;
* `==` (also equal to an int when the denominator is 1), `__hash__` consistent with `==` (hint: `hash(int)` for whole
  numbers, `hash((num, den))` otherwise), `<` and the other orderings (use `functools.total_ordering`);
* `__float__`; `__bool__` (False only for zero).

**`RunConfig`** — a frozen dataclass with fields `lr: float = 3e-4`, `batch_size: int = 32`, `split: Split =
Split.TRAIN`, `tags: list[str]` (default: a new empty list each time). `__post_init__` raises `ValueError` if
`lr` isn't in (0, 1] or `batch_size < 1`. `with_batch(n)` returns a modified **copy** (`dataclasses.replace`).

**`Split`** — a `StrEnum` with members TRAIN, VALID, TEST whose values are `"train"`, `"valid"`, `"test"`.
"""

import dataclasses

from dataclasses import dataclass, field

from enum import StrEnum, auto

from functools import total_ordering

from math import gcd

@total_ordering
class Ratio:
    __slots__ = ("num", "den")
    def __init__(self, num: int, den: int = 1):
        raise NotImplementedError  # TODO: implement

    @staticmethod
    def _coerce(other):
        if isinstance(other, Ratio):
            return other
        if isinstance(other, int) and not isinstance(other, bool):
            return Ratio(other, 1)
        return None

    def __repr__(self):
        raise NotImplementedError  # TODO: implement

    def __str__(self):
        raise NotImplementedError  # TODO: implement

    def __add__(self, other):
        raise NotImplementedError  # TODO: implement

    __radd__ = __add__
    def __sub__(self, other):
        raise NotImplementedError  # TODO: implement

    def __rsub__(self, other):
        raise NotImplementedError  # TODO: implement

    def __mul__(self, other):
        raise NotImplementedError  # TODO: implement

    __rmul__ = __mul__
    def __eq__(self, other):
        raise NotImplementedError  # TODO: implement

    def __hash__(self):
        raise NotImplementedError  # TODO: implement

    def __lt__(self, other):
        raise NotImplementedError  # TODO: implement

    def __float__(self):
        raise NotImplementedError  # TODO: implement

    def __bool__(self):
        raise NotImplementedError  # TODO: implement


class Split(StrEnum):
    TRAIN = auto()
    VALID = auto()
    TEST = auto()

@dataclass(frozen=True)
class RunConfig:
    lr: float = 3e-4
    batch_size: int = 32
    split: Split = Split.TRAIN
    tags: list[str] = field(default_factory=list)
    def __post_init__(self):
        raise NotImplementedError  # TODO: implement

    def with_batch(self, n: int) -> "RunConfig":
        raise NotImplementedError  # TODO: implement
