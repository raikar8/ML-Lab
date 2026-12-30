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
    s = text.strip().lower().replace(" ", "")
    scale = 1
    if s.endswith("khz"):
        s, scale = s[:-3], 1000
    try:
        value = int(s) * scale
    except ValueError as err:
        raise ConfigError(f"sample rate {text!r} is not an integer") from err
    if value <= 0:
        raise ConfigError(f"sample rate must be positive, got {value}")
    return value


def load_settings(d: dict) -> tuple[int, int]:
    problems = []
    sample_rate = channels = None
    try:
        sample_rate = parse_sample_rate(str(d.get("sample_rate", "16000")))
    except ConfigError as e:
        problems.append(str(e))
    ch = d.get("channels", 1)
    if isinstance(ch, bool) or not isinstance(ch, int) or ch not in (1, 2):
        problems.append(f"channels must be 1 or 2, got {ch!r}")
    else:
        channels = ch
    if problems:
        raise ConfigError("; ".join(problems))
    return sample_rate, channels


def safe_mean(values):
    total, n = 0.0, 0
    for v in values:
        try:
            x = float(v)
        except (ValueError, TypeError):
            continue
        total += x
        n += 1
    return total / n if n else None


def call_with_retry(fn, attempts: int, retry_on: tuple):
    last = None
    for _ in range(attempts):
        try:
            return fn()
        except retry_on as e:
            last = e
    raise last
