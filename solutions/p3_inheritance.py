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
        self.name = name
        self.calls = 0

    @abstractmethod
    def forward(self, x: list[float]) -> list[float]:
        ...

    def __call__(self, x: list[float]) -> list[float]:
        self.calls += 1
        return self.forward(x)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


class Scale(Layer):
    def __init__(self, factor: float):
        super().__init__(f"scale{factor}")
        self.factor = factor

    def forward(self, x):
        return [v * self.factor for v in x]


class ReLU(Layer):
    def __init__(self):
        super().__init__("relu")

    def forward(self, x):
        return [max(0.0, v) for v in x]


class Bias(Layer):
    def __init__(self, b: float):
        super().__init__("bias")
        self.b = b

    def forward(self, x):
        return [v + self.b for v in x]


class Sequential(Layer):
    def __init__(self, *layers: Layer):
        super().__init__("seq")
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, i: int) -> Layer:
        return self.layers[i]

    def count_calls(self) -> dict[str, int]:
        return {layer.name: layer.calls for layer in self.layers}


def run_all(layers, x):
    for layer in layers:
        x = layer(x)
    return x


# given
@runtime_checkable
class SupportsForward(Protocol):
    def forward(self, x: list[float]) -> list[float]:
        ...
