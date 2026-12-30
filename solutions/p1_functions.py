"""
title: Functions — defaults, keyword arguments, *args and the mutable-default trap
week: 0
day: 4
level: easy
time: 35
tags: python, beginner, functions, course
core: yes

* `clip(x, low=-1.0, high=1.0)` — limit x to [low, high]; raise `ValueError` if `low > high`.
* `mean(*values)` — the average of any number of arguments: `mean(1, 2, 3) == 2.0`; `ValueError` with no arguments.
* `append_item(item, items=None)` — append `item` to `items` and return the list; when `items` isn't given, start a
  **new** list every call (don't use `[]` as the default).
* `apply_n(f, x, n)` — apply the function `f` to `x`, `n` times: `apply_n(double, 1, 3) == 8`.
* `describe(name, *, unit="", digits=2, **extra)` — keyword-only formatting: `describe("snr", 12.345, ...)` is not
  allowed; `describe("snr", value=12.345, unit="dB")` → `"snr = 12.35 dB"`; extra keyword arguments are appended
  sorted by key as `" (k=v)"`, e.g. `describe("lr", value=0.1, digits=1, step=3)` → `"lr = 0.1 (step=3)"`.
"""


def clip(x: float, low: float = -1.0, high: float = 1.0) -> float:
    """clip(3) == 1.0, clip(-3, low=-2) == -2, clip(0.5, 0, 1) == 0.5"""
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(high, x))


def mean(*values: float) -> float:
    """mean(1, 2, 3) == 2.0"""
    if not values:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)


def append_item(item, items=None) -> list:
    """append_item(1) == [1]; calling append_item(2) afterwards gives [2], not [1, 2]."""
    if items is None:
        items = []
    items.append(item)
    return items


def apply_n(f, x, n: int):
    """apply_n(lambda v: v * 2, 1, 3) == 8; apply_n(f, x, 0) == x"""
    for _ in range(n):
        x = f(x)
    return x


def describe(name: str, *, value: float, unit: str = "", digits: int = 2, **extra) -> str:
    """describe("snr", value=12.345, unit="dB") == "snr = 12.35 dB" """
    text = f"{name} = {value:.{digits}f}"
    if unit:
        text += f" {unit}"
    for k in sorted(extra):
        text += f" ({k}={extra[k]})"
    return text
