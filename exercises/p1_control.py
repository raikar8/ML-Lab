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
    raise NotImplementedError  # TODO: implement


def collatz_steps(n: int) -> int:
    """collatz_steps(1) == 0, collatz_steps(6) == 8, collatz_steps(27) == 111"""
    raise NotImplementedError  # TODO: implement


def first_index_above(xs: list[float], threshold: float) -> int:
    """first_index_above([1, 5, 2, 7], 4) == 1; first_index_above([1, 2], 9) == -1"""
    raise NotImplementedError  # TODO: implement


def count_vowels(text: str) -> int:
    """count_vowels("Speech Enhancement") == 6"""
    raise NotImplementedError  # TODO: implement


def running_max(xs: list[float]) -> list[float]:
    """running_max([3, 1, 4, 1, 5]) == [3, 3, 4, 4, 5]"""
    raise NotImplementedError  # TODO: implement
