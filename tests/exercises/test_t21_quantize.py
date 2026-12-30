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


def test_params_and_roundtrip():
    x = torch.tensor([-0.6, 0.1, 1.27])
    s, z = m.quant_params(x, 8)
    assert torch.isclose(s, torch.tensor(0.01)) and z == 0
    assert m.quantize(x, s, z).tolist() == [-60.0, 10.0, 127.0]
    xr = torch.randn(1000)
    for sym in (True, False):
        s, z = m.quant_params(xr, 8, sym)
        assert (m.dequantize(m.quantize(xr, s, z, 8, sym), s, z) - xr).abs().max() <= s / 2 + 1e-6
    s, z = m.quant_params(torch.tensor([0.5, 2.0]), 8, symmetric=False)
    assert m.dequantize(m.quantize(torch.zeros(1), s, z, 8, False), s, z).item() == 0.0


def test_granularity_matches_reference_and_ordering():
    w = torch.randn(8, 128) * torch.logspace(-2, 1, 8)[:, None]
    pc = m.per_channel_fake_quant(w, 4)
    assert torch.allclose(pc, ref.fake_quant(w, 4, dim=0), atol=1e-6)
    pg = m.per_group_fake_quant(w, 4, 32)
    assert torch.allclose(pg, ref.group_fake_quant(w, 4, 32), atol=1e-6)
    pt_err = (ref.fake_quant(w, 4) - w).pow(2).mean()
    assert (pg - w).pow(2).mean() <= (pc - w).pow(2).mean() < pt_err


def test_clipping_helps_with_outliers():
    x = torch.cat([torch.randn(5000), torch.tensor([50.0])])
    c = m.best_clip(x, 4)
    assert c < 50.0
    assert (ref.fake_quant(x, 4, clip=c) - x).pow(2).mean() < (ref.fake_quant(x, 4) - x).pow(2).mean()
