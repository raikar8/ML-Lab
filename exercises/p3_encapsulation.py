"""
title: Encapsulation — properties with validation, class attributes and static helpers
week: 0
day: 2
level: easy
time: 35
tags: python, oop, properties, encapsulation, course
core: yes

**`Channel(name, gain_db=0.0)`** — one mixer channel.
* `gain_db` is a **property** with a setter: values outside [-60, 24] raise `ValueError`; store it as a float.
  The initialiser must also go through the setter (so `Channel("x", 99)` raises).
* `linear_gain` — a **read-only** property: `10 ** (gain_db / 20)`.
* `muted` — a plain bool attribute, initially False; `process(samples)` returns a new list: zeros if muted, else each
  sample times `linear_gain`.
* A **class attribute** `created` counts how many channels were ever created (increment in `__init__` via the class).
* A **static method** `db_to_linear(db)`, used by `linear_gain`.

**`Mixer()`** — holds channels by name.
* `add(channel)` — `ValueError` on a duplicate name; `channel_names()` → sorted names;
* `mix(signals)` — `signals` maps name → list of samples (all the same length, else `ValueError`); return the
  sample-wise sum of every channel's processed signal (channels missing from `signals` are skipped).
* Keep channels in an internal attribute (leading underscore), not a public dict.
"""

class Channel:
    created = 0
    def __init__(self, name: str, gain_db: float = 0.0):
        raise NotImplementedError  # TODO: implement

    @property
    def gain_db(self) -> float:
        raise NotImplementedError  # TODO: implement

    @gain_db.setter
    def gain_db(self, value: float) -> None:
        raise NotImplementedError  # TODO: implement

    @property
    def linear_gain(self) -> float:
        raise NotImplementedError  # TODO: implement

    @staticmethod
    def db_to_linear(db: float) -> float:
        raise NotImplementedError  # TODO: implement

    def process(self, samples: list[float]) -> list[float]:
        raise NotImplementedError  # TODO: implement


class Mixer:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def add(self, channel: Channel) -> None:
        raise NotImplementedError  # TODO: implement

    def channel_names(self) -> list[str]:
        raise NotImplementedError  # TODO: implement

    def mix(self, signals: dict[str, list[float]]) -> list[float]:
        raise NotImplementedError  # TODO: implement
