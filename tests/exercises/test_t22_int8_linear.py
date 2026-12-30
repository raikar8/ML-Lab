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


def test_multiplier():
    for r in (0.3, 0.0007, 0.99, 0.5):
        m0, sh = m.quantize_multiplier(r)
        assert (1 << 30) <= m0 < (1 << 31) and abs(m0 / 2 ** sh - r) < 1e-9


def test_layer_matches_float_reference():
    X, w, b = torch.randn(32, 64), torch.randn(16, 64) * 0.1, torch.randn(16) * 0.1
    xs, _ = ref.quant_params(X, 8); ws, _ = ref.quant_params(w, 8)
    out = X @ w.T + b
    ys, _ = ref.quant_params(out, 8)
    xq, wq = ref.quantize(X, xs, 0).to(torch.int8), ref.quantize(w, ws, 0).to(torch.int8)
    bq = m.quantize_bias(b, xs, ws)
    y = m.int8_linear(xq, wq, bq, xs, ws, ys)
    assert y.dtype == torch.int32 and y.min() >= -128 and y.max() <= 127
    expect = torch.clamp(torch.round(((xq.int() @ wq.int().T) + bq) * (xs * ws / ys)), -128, 127)
    assert (y - expect).abs().max() <= 1
    assert (y * ys - out).abs().max() < 3 * ys


def test_requantize_rounds_and_saturates():
    m0, sh = m.quantize_multiplier(0.5)
    assert m.requantize(torch.tensor([3, -3, 1000, -1000]), m0, sh).tolist() == [2, -1, 127, -128]
