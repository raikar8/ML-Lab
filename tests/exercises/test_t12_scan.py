import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))
torch.manual_seed(0)


def uses(fn_name):
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    return any(isinstance(n, ast.Attribute) and n.attr == fn_name for n in ast.walk(tree))

import random


def test_recurrence_and_combine():
    a, b = torch.full((1, 4, 1), 0.5), torch.ones(1, 4, 1)
    assert m.linear_recurrence(a, b)[0, :, 0].tolist() == [1.0, 1.5, 1.75, 1.875]
    x, y, z = [(torch.rand(3), torch.randn(3)) for _ in range(3)]
    l, r = m.combine(m.combine(x, y), z), m.combine(x, m.combine(y, z))
    assert torch.allclose(l[0], r[0]) and torch.allclose(l[1], r[1], atol=1e-6)     # associativity


def test_parallel_scan_matches():
    for T in (1, 2, 5, 16, 37):
        a, b = torch.rand(2, T, 3), torch.randn(2, T, 3)
        assert torch.allclose(m.parallel_scan(a, b), m.linear_recurrence(a, b), atol=1e-5)
    src = Path(m.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parallel_scan")
    assert not any(isinstance(n, ast.For) for n in ast.walk(fn)), "loop over rounds (while), not over time steps"
