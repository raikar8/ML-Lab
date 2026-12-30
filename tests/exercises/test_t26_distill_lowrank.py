import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from helpers import key_of, load

m = load(key_of(__file__))
torch.manual_seed(0)


def uses(attr):
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    return any(isinstance(n, ast.Attribute) and n.attr == attr for n in ast.walk(tree))

from tiny_tf import compress as ref


def test_kd_loss():
    s, t = torch.randn(4, 10), torch.randn(4, 10)
    assert torch.allclose(m.kd_loss(s, t, 3.0), ref.kd_loss(s, t, 3.0), atol=1e-6)
    assert m.kd_loss(t.clone(), t) < 1e-6
    y = torch.tensor([1, 2, 3, 4])
    assert torch.allclose(m.kd_loss(s, t, 2.0, y, 0.3), ref.kd_loss(s, t, 2.0, y, 0.3), atol=1e-6)


def test_svd_and_low_rank_layer():
    w = torch.randn(20, 5) @ torch.randn(5, 30)
    A, B = m.svd_factorise(w, 5)
    assert torch.allclose(A @ B, w, atol=1e-4)
    lin = nn.Linear(30, 20)
    with torch.no_grad():
        lin.weight.copy_(w)
    lr = m.low_rank_linear(lin, 5)
    x = torch.randn(7, 30)
    assert torch.allclose(lr(x), lin(x), atol=1e-4)
    assert sum(p.numel() for p in lr.parameters()) < sum(p.numel() for p in lin.parameters())
    assert m.rank_for_energy(w, 0.999) <= 5 and m.rank_for_energy(torch.eye(10), 0.5) == 5
