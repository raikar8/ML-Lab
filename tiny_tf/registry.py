"""Name → class registries (the Factory/Registry pattern from P3/E2), so a config string picks the implementation."""
from __future__ import annotations


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type] = {}

    def register(self, name: str):
        def deco(cls):
            if name in self._items:
                raise KeyError(f"{self.kind} {name!r} already registered")
            self._items[name] = cls
            return cls
        return deco

    def get(self, name: str) -> type:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} {name!r}; available: {', '.join(sorted(self._items))}") from None

    def names(self) -> list[str]:
        return sorted(self._items)


ATTENTION = Registry("attention")
FFN = Registry("ffn")
NORM = Registry("norm")
POS = Registry("positional encoding")
