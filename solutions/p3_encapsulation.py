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
        self.name = name
        self.gain_db = gain_db
        self.muted = False
        Channel.created += 1

    @property
    def gain_db(self) -> float:
        return self._gain_db

    @gain_db.setter
    def gain_db(self, value: float) -> None:
        if not -60.0 <= value <= 24.0:
            raise ValueError(f"gain {value} dB outside [-60, 24]")
        self._gain_db = float(value)

    @property
    def linear_gain(self) -> float:
        return Channel.db_to_linear(self._gain_db)

    @staticmethod
    def db_to_linear(db: float) -> float:
        return 10 ** (db / 20)

    def process(self, samples: list[float]) -> list[float]:
        if self.muted:
            return [0.0] * len(samples)
        g = self.linear_gain
        return [s * g for s in samples]


class Mixer:
    def __init__(self):
        self._channels: dict[str, Channel] = {}

    def add(self, channel: Channel) -> None:
        if channel.name in self._channels:
            raise ValueError(f"duplicate channel {channel.name!r}")
        self._channels[channel.name] = channel

    def channel_names(self) -> list[str]:
        return sorted(self._channels)

    def mix(self, signals: dict[str, list[float]]) -> list[float]:
        lengths = {len(v) for v in signals.values()}
        if len(lengths) > 1:
            raise ValueError("all signals must have the same length")
        n = lengths.pop() if lengths else 0
        out = [0.0] * n
        for name, samples in signals.items():
            ch = self._channels.get(name)
            if ch is None:
                continue
            for i, v in enumerate(ch.process(samples)):
                out[i] += v
        return out
