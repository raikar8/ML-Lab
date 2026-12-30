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
        if den == 0:
            raise ZeroDivisionError("denominator is zero")
        if den < 0:
            num, den = -num, -den
        g = gcd(num, den) or 1
        self.num, self.den = num // g, den // g

    @staticmethod
    def _coerce(other):
        if isinstance(other, Ratio):
            return other
        if isinstance(other, int) and not isinstance(other, bool):
            return Ratio(other, 1)
        return None

    def __repr__(self):
        return f"Ratio({self.num}, {self.den})"

    def __str__(self):
        return str(self.num) if self.den == 1 else f"{self.num}/{self.den}"

    def __add__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return Ratio(self.num * o.den + o.num * self.den, self.den * o.den)

    __radd__ = __add__

    def __sub__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return Ratio(self.num * o.den - o.num * self.den, self.den * o.den)

    def __rsub__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return o - self

    def __mul__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return Ratio(self.num * o.num, self.den * o.den)

    __rmul__ = __mul__

    def __eq__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return (self.num, self.den) == (o.num, o.den)

    def __hash__(self):
        return hash(self.num) if self.den == 1 else hash((self.num, self.den))

    def __lt__(self, other):
        o = Ratio._coerce(other)
        if o is None:
            return NotImplemented
        return self.num * o.den < o.num * self.den

    def __float__(self):
        return self.num / self.den

    def __bool__(self):
        return self.num != 0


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
        if not 0 < self.lr <= 1:
            raise ValueError("lr must be in (0, 1]")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")

    def with_batch(self, n: int) -> "RunConfig":
        return dataclasses.replace(self, batch_size=n)
