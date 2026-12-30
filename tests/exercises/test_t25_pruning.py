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



def test_magnitude_and_24():
    w = torch.randn(16, 32)
    mk = m.magnitude_mask(w, 0.75)
    assert mk.sum() == w.numel() - int(0.75 * w.numel())
    assert w[mk].abs().min() >= w[~mk].abs().max()
    m24 = m.two_four_mask(w)
    assert (m24.reshape(-1, 4).sum(1) == 2).all()
    g = w.reshape(-1, 4).abs(); k = m24.reshape(-1, 4)
    assert ((g * k).sum(1) >= g.topk(2, 1).values.sum(1) - 1e-6).all()


def test_wanda_protects_high_activation_channels():
    w = torch.randn(8, 16) * 0.1
    w[:, 0] = 0.01                                            # tiny weights …
    X = torch.randn(200, 16); X[:, 0] *= 1000                  # … on a huge-activation channel
    wm = m.wanda_mask(w, X, 0.5)
    assert wm[:, 0].all() and (wm.sum(1) == 8).all()
    assert not m.magnitude_mask(w, 0.5)[:, 0].any()            # magnitude pruning drops them


def test_structured_shrinks_layer():
    lin = nn.Linear(10, 6)
    keep = m.channel_mask(lin.weight, 4)
    small = m.apply_structured(lin, keep)
    x = torch.randn(3, 10)
    assert small.weight.shape == (4, 10) and torch.allclose(small(x), lin(x)[:, keep])
