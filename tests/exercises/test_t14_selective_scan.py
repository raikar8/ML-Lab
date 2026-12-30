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

from tiny_tf.ssm import selective_scan as ref_scan


def inputs(T=19):
    Bt, d, N = 2, 3, 4
    return (torch.randn(Bt, T, d), torch.rand(Bt, T, d), -torch.rand(d, N) - 0.1, torch.randn(Bt, T, N),
            torch.randn(Bt, T, N), torch.randn(d))


def test_matches_reference():
    args = inputs()
    y, h = m.selective_scan(*args)
    ry, rh = ref_scan(*args, return_state=True)
    assert torch.allclose(y, ry, atol=1e-5) and torch.allclose(h, rh, atol=1e-5)


def test_streaming_equals_one_shot():
    args = inputs(40)
    one, _ = m.selective_scan(*args)
    for chunk in (1, 7, 16):
        assert torch.allclose(m.streaming(*args, chunk=chunk), one, atol=1e-5)


def test_selectivity():
    x = torch.zeros(1, 30, 1); x[0, 5, 0] = 1.0
    A, B, C, D = -torch.ones(1, 1), torch.ones(1, 30, 1), torch.ones(1, 30, 1), torch.zeros(1)
    keep = torch.full((1, 30, 1), 1e-3); keep[0, 5, 0] = 5.0                 # take the pulse, then hold it
    y, _ = m.selective_scan(x, keep, A, B, C, D)
    assert y[0, -1, 0] > 0.9                                               # remembered 25 steps later
    ignore = torch.full((1, 30, 1), 1e-3)
    y, _ = m.selective_scan(x, ignore, A, B, C, D)
    assert y[0, -1, 0] < 0.01                                              # tiny Δ at the pulse: ignored
