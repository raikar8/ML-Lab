"""
title: Errors — validation, custom exceptions, chaining and retries
week: 0
day: 2
level: easy
time: 35
tags: python, exceptions, validation, course
core: yes

* `ConfigError` — your own exception class, a subclass of `ValueError`.
* `parse_sample_rate(text)` — `"16000"` or `" 16 kHz "`/`"16khz"` (case-insensitive) → `16000`. Anything that
  isn't a positive integer (after removing an optional `khz` suffix, which multiplies by 1000) raises `ConfigError`
  **chained** to the original error (`raise ConfigError(...) from err`) when there was one.
* `load_settings(d)` — from a dict, return `(sample_rate, channels)`: `sample_rate` via `parse_sample_rate`
  (default `"16000"` if missing), `channels` an int 1 or 2 (default 1). Collect **all** problems and raise one
  `ConfigError` whose message joins them with `"; "`.
* `safe_mean(values)` — the mean of the items that convert to float; skip the ones that raise `ValueError` or
  `TypeError` (and only those); return `None` if nothing converted.
* `call_with_retry(fn, attempts, retry_on)` — call `fn()` up to `attempts` times; retry only when it raises an
  exception of a type in the tuple `retry_on`; re-raise the last such exception if all attempts fail; any other
  exception propagates immediately.
"""

class ConfigError(ValueError):
    """A configuration value is invalid."""

def parse_sample_rate(text: str) -> int:
    raise NotImplementedError  # TODO: implement


def load_settings(d: dict) -> tuple[int, int]:
    raise NotImplementedError  # TODO: implement


def safe_mean(values):
    raise NotImplementedError  # TODO: implement


def call_with_retry(fn, attempts: int, retry_on: tuple):
    raise NotImplementedError  # TODO: implement
