"""
title: Loops and decisions — FizzBuzz, Collatz, searching and counting
week: 0
day: 3
level: easy
time: 35
tags: python, beginner, loops, control-flow, course
core: yes

Practise `if/elif/else`, `for`, `while`, `break` and accumulators.

* `fizzbuzz(n)` — a list for 1..n: `"FizzBuzz"` for multiples of 15, `"Fizz"` for 3, `"Buzz"` for 5, else the number
  as a string.
* `collatz_steps(n)` — how many steps the Collatz rule (even → n // 2, odd → 3n + 1) takes to reach 1. `ValueError`
  for n < 1.
* `first_index_above(xs, threshold)` — index of the first item greater than `threshold`, or -1. Use a loop with `break`
  or `return`, not `list.index`.
* `count_vowels(text)` — number of a/e/i/o/u, case-insensitive.
* `running_max(xs)` — list where item i is the largest of `xs[0..i]`. Empty in → empty out.
"""


def fizzbuzz(n: int) -> list[str]:
    """fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]"""
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out


def collatz_steps(n: int) -> int:
    """collatz_steps(1) == 0, collatz_steps(6) == 8, collatz_steps(27) == 111"""
    if n < 1:
        raise ValueError("n must be >= 1")
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


def first_index_above(xs: list[float], threshold: float) -> int:
    """first_index_above([1, 5, 2, 7], 4) == 1; first_index_above([1, 2], 9) == -1"""
    for i, x in enumerate(xs):
        if x > threshold:
            return i
    return -1


def count_vowels(text: str) -> int:
    """count_vowels("Speech Enhancement") == 6"""
    total = 0
    for ch in text.lower():
        if ch in "aeiou":
            total += 1
    return total


def running_max(xs: list[float]) -> list[float]:
    """running_max([3, 1, 4, 1, 5]) == [3, 3, 4, 4, 5]"""
    out = []
    best = None
    for x in xs:
        if best is None or x > best:
            best = x
        out.append(best)
    return out
