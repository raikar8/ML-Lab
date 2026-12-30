"""
title: Designing with objects — stateful effects, a composite chain and a factory
week: 0
day: 5
level: medium
time: 50
tags: python, oop, composition, design-patterns, audio, course
core: yes

* `Effect(ABC)` (given) — abstract `process(samples) -> list[float]` and `reset()`.
* `Gain(db)` — multiply by `10 ** (db / 20)`; `reset` does nothing.
* `Delay(delay, mix)` — output `y[n] = x[n] + mix * x[n - delay]`, where samples before the start count as 0. It is
  **stateful across calls**: processing a signal in several chunks must give exactly the same output as processing it in
  one go. Keep the last `delay` input samples between calls (a list or deque). `reset()` clears that history.
  `ValueError` if `delay < 1`.
* `Chain(effects)` — a composite: it is itself an `Effect`; `process` runs effects in order; `reset` resets all;
  `then(effect)` returns a **new** Chain (the original is unchanged); `__len__`.
* `REGISTRY` and `build(spec)` — `REGISTRY` is a dict from names (`"gain"`, `"delay"`) to classes; `build({"kind":
  "delay", "delay": 2, "mix": 0.5})` creates the effect from the remaining keys. Unknown kinds raise `KeyError` whose
  message lists the valid kinds. No `if/elif` chain on the kind.
"""

from abc import ABC, abstractmethod

from collections import deque

class Effect(ABC):
    @abstractmethod
    def process(self, samples: list[float]) -> list[float]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...

class Gain(Effect):
    def __init__(self, db: float):
        raise NotImplementedError  # TODO: implement

    def process(self, samples):
        raise NotImplementedError  # TODO: implement

    def reset(self):
        raise NotImplementedError  # TODO: implement


class Delay(Effect):
    def __init__(self, delay: int, mix: float):
        raise NotImplementedError  # TODO: implement

    def reset(self):
        raise NotImplementedError  # TODO: implement

    def process(self, samples):
        raise NotImplementedError  # TODO: implement


class Chain(Effect):
    def __init__(self, effects):
        raise NotImplementedError  # TODO: implement

    def process(self, samples):
        raise NotImplementedError  # TODO: implement

    def reset(self):
        raise NotImplementedError  # TODO: implement

    def then(self, effect: Effect) -> "Chain":
        raise NotImplementedError  # TODO: implement

    def __len__(self):
        raise NotImplementedError  # TODO: implement


REGISTRY = {"gain": Gain, "delay": Delay}

def build(spec: dict) -> Effect:
    raise NotImplementedError  # TODO: implement
