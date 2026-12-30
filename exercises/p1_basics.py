"""
title: First functions — numbers, strings and f-strings
week: 0
day: 2
level: easy
time: 30
tags: python, beginner, strings, numbers, course
core: yes

Your first exercise. Each function below has a docstring saying exactly what it must return, with examples.
Replace `raise NotImplementedError` with your code (keep the 4-space indentation inside the function), then press
**Run**. The test output tells you which examples still fail.

* `celsius_to_fahrenheit(c)` — `c * 9 / 5 + 32`.
* `is_leap_year(year)` — divisible by 4, except centuries, which must be divisible by 400.
* `format_duration(seconds)` — `3725` → `"1h 02m 05s"`; minutes and seconds always 2 digits.
* `initials(full_name)` — `"ada  lovelace"` → `"A.L."`.
* `is_palindrome(text)` — ignore case and anything that isn't a letter or digit.
"""

def celsius_to_fahrenheit(c: float) -> float:
    """Convert Celsius to Fahrenheit. Example: celsius_to_fahrenheit(100) == 212.0"""
    raise NotImplementedError  # TODO: implement


def is_leap_year(year: int) -> bool:
    """True for leap years. Examples: 2024 → True, 1900 → False, 2000 → True, 2026 → False."""
    raise NotImplementedError  # TODO: implement


def format_duration(seconds: int) -> str:
    """Format a number of seconds as hours, minutes and seconds. Example: 3725 → "1h 02m 05s", 59 → "0h 00m 59s"."""
    raise NotImplementedError  # TODO: implement


def initials(full_name: str) -> str:
    """Capital initials with dots. Examples: "ada  lovelace" → "A.L.", "Grace Brewster Hopper" → "G.B.H."."""
    raise NotImplementedError  # TODO: implement


def is_palindrome(text: str) -> bool:
    """True if text reads the same backwards, ignoring case and non-alphanumeric characters.
    Examples: "A man, a plan, a canal: Panama" → True, "speech" → False, "" → True."""
    raise NotImplementedError  # TODO: implement
