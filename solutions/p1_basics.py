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
    return c * 9 / 5 + 32


def is_leap_year(year: int) -> bool:
    """True for leap years. Examples: 2024 → True, 1900 → False, 2000 → True, 2026 → False."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def format_duration(seconds: int) -> str:
    """Format a number of seconds as hours, minutes and seconds. Example: 3725 → "1h 02m 05s", 59 → "0h 00m 59s"."""
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s"


def initials(full_name: str) -> str:
    """Capital initials with dots. Examples: "ada  lovelace" → "A.L.", "Grace Brewster Hopper" → "G.B.H."."""
    return "".join(word[0].upper() + "." for word in full_name.split())


def is_palindrome(text: str) -> bool:
    """True if text reads the same backwards, ignoring case and non-alphanumeric characters.
    Examples: "A man, a plan, a canal: Panama" → True, "speech" → False, "" → True."""
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]
