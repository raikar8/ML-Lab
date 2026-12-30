"""
title: Inheritance and polymorphism — a tiny layer library with an abstract base class
week: 0
day: 3
level: medium
time: 45
tags: python, oop, inheritance, abc, polymorphism, protocol, course
core: yes

Build a mini "neural network" library on plain Python lists — the same shape as `torch.nn`.

* `Layer(ABC)` — `__init__(self, name)` stores `name` and sets `calls = 0`; abstract method `forward(x)`;
  concrete `__call__(x)` increments `calls` and returns `self.forward(x)` (the template-method pattern);
  `__repr__` → `ClassName(name)`. `Layer` itself can't be instantiated.
* `Scale(factor)` — name `f"scale{factor}"`; multiplies every value.
* `ReLU()` — name `"relu"`; `max(0.0, v)`.
* `Bias(b)` — name `"bias"`; adds `b`.
* `Sequential(*layers)` — **is a** `Layer` (name `"seq"`) **and has** layers (composite): `forward` runs them in order;
  `__len__`, `__getitem__` (index → layer); `count_calls()` → dict name → calls over its layers.
* `run_all(layers, x)` — a function that applies every layer in turn (polymorphism: no `isinstance` or type checks).
* `SupportsForward` (given) — a `Protocol`; a class with a `forward` method satisfies it without inheriting.

Every subclass must call `super().__init__(...)`.
"""

from abc import ABC, abstractmethod

from typing import Protocol, runtime_checkable

class Layer(ABC):
    def __init__(self, name: str):
        raise NotImplementedError  # TODO: implement

    @abstractmethod
    def forward(self, x: list[float]) -> list[float]:
        raise NotImplementedError  # TODO: implement

    def __call__(self, x: list[float]) -> list[float]:
        raise NotImplementedError  # TODO: implement

    def __repr__(self) -> str:
        raise NotImplementedError  # TODO: implement


class Scale(Layer):
    def __init__(self, factor: float):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


class ReLU(Layer):
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


class Bias(Layer):
    def __init__(self, b: float):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement


class Sequential(Layer):
    def __init__(self, *layers: Layer):
        raise NotImplementedError  # TODO: implement

    def forward(self, x):
        raise NotImplementedError  # TODO: implement

    def __len__(self) -> int:
        raise NotImplementedError  # TODO: implement

    def __getitem__(self, i: int) -> Layer:
        raise NotImplementedError  # TODO: implement

    def count_calls(self) -> dict[str, int]:
        raise NotImplementedError  # TODO: implement


def run_all(layers, x):
    raise NotImplementedError  # TODO: implement


@runtime_checkable
class SupportsForward(Protocol):
    def forward(self, x: list[float]) -> list[float]:
        ...
