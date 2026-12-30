"""
title: Your first classes — AudioClip and a ring buffer
week: 0
day: 1
level: easy
time: 40
tags: python, oop, classes, beginner, course
core: yes

Write two small classes. Remember: every method takes `self` first, and attributes are stored with `self.name = ...`.

**`AudioClip(name, samples, rate)`**
* store `name`, a **copy** of `samples` as a list, and `rate`; `ValueError` if `rate <= 0`;
* `duration()` → seconds (`len(samples) / rate`);
* `apply_gain(g)` → multiply every sample by `g` in place (returns nothing);
* `peak()` → the largest absolute sample (0.0 for an empty clip);
* `__repr__` → `AudioClip(name='intro', n=4, rate=16000)`;
* class method `silence(seconds, rate=16000)` → a clip named `"silence"` full of zeros (`int(seconds * rate)` samples).

**`RingBuffer(capacity)`** — keeps the most recent `capacity` items.
* `ValueError` if `capacity < 1`; a read-only property `capacity`;
* `push(item)`; when full, the oldest item is dropped;
* `to_list()` → items oldest first; `__len__` → number of items held;
* `is_full()` → bool. Don't use `collections.deque` — use a list and indices (or slicing) yourself.
"""

class AudioClip:
    def __init__(self, name: str, samples: list[float], rate: int):
        raise NotImplementedError  # TODO: implement

    def duration(self) -> float:
        raise NotImplementedError  # TODO: implement

    def apply_gain(self, g: float) -> None:
        raise NotImplementedError  # TODO: implement

    def peak(self) -> float:
        raise NotImplementedError  # TODO: implement

    def __repr__(self) -> str:
        raise NotImplementedError  # TODO: implement

    @classmethod
    def silence(cls, seconds: float, rate: int = 16000) -> "AudioClip":
        raise NotImplementedError  # TODO: implement


class RingBuffer:
    def __init__(self, capacity: int):
        raise NotImplementedError  # TODO: implement

    @property
    def capacity(self) -> int:
        raise NotImplementedError  # TODO: implement

    def push(self, item) -> None:
        raise NotImplementedError  # TODO: implement

    def to_list(self) -> list:
        raise NotImplementedError  # TODO: implement

    def __len__(self) -> int:
        raise NotImplementedError  # TODO: implement

    def is_full(self) -> bool:
        raise NotImplementedError  # TODO: implement
