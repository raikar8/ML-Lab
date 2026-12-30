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
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.name = name
        self.samples = list(samples)
        self.rate = rate

    def duration(self) -> float:
        return len(self.samples) / self.rate

    def apply_gain(self, g: float) -> None:
        self.samples = [s * g for s in self.samples]

    def peak(self) -> float:
        return max((abs(s) for s in self.samples), default=0.0)

    def __repr__(self) -> str:
        return f"AudioClip(name={self.name!r}, n={len(self.samples)}, rate={self.rate})"

    @classmethod
    def silence(cls, seconds: float, rate: int = 16000) -> "AudioClip":
        return cls("silence", [0.0] * int(seconds * rate), rate)


class RingBuffer:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._data = [None] * capacity
        self._start = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        return len(self._data)

    def push(self, item) -> None:
        end = (self._start + self._size) % self.capacity
        self._data[end] = item
        if self._size < self.capacity:
            self._size += 1
        else:
            self._start = (self._start + 1) % self.capacity

    def to_list(self) -> list:
        return [self._data[(self._start + i) % self.capacity] for i in range(self._size)]

    def __len__(self) -> int:
        return self._size

    def is_full(self) -> bool:
        return self._size == self.capacity
