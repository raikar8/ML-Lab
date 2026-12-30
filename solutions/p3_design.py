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


# given
class Effect(ABC):
    @abstractmethod
    def process(self, samples: list[float]) -> list[float]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...


class Gain(Effect):
    def __init__(self, db: float):
        self.g = 10 ** (db / 20)

    def process(self, samples):
        return [s * self.g for s in samples]

    def reset(self):
        pass


class Delay(Effect):
    def __init__(self, delay: int, mix: float):
        if delay < 1:
            raise ValueError("delay must be >= 1")
        self.delay, self.mix = delay, mix
        self.reset()

    def reset(self):
        self.history = deque([0.0] * self.delay, maxlen=self.delay)

    def process(self, samples):
        out = []
        for x in samples:
            out.append(x + self.mix * self.history[0])
            self.history.append(x)
        return out


class Chain(Effect):
    def __init__(self, effects):
        self.effects = list(effects)

    def process(self, samples):
        for e in self.effects:
            samples = e.process(samples)
        return samples

    def reset(self):
        for e in self.effects:
            e.reset()

    def then(self, effect: Effect) -> "Chain":
        return Chain(self.effects + [effect])

    def __len__(self):
        return len(self.effects)


REGISTRY = {"gain": Gain, "delay": Delay}


def build(spec: dict) -> Effect:
    params = dict(spec)
    kind = params.pop("kind")
    try:
        cls = REGISTRY[kind]
    except KeyError:
        raise KeyError(f"unknown effect {kind!r}; valid: {', '.join(sorted(REGISTRY))}") from None
    return cls(**params)
