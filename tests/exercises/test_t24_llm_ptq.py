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

import math

from tiny_tf import compress as ref


def test_smooth_is_exact_and_flattens_outliers():
    X = torch.randn(128, 32); X[:, 5] *= 60
    w = torch.randn(16, 32)
    xs, ws = m.smooth(X, w)
    assert torch.allclose(xs @ ws.T, X @ w.T, atol=1e-3)
    assert xs.abs().amax(0).max() / xs.abs().amax(0).median() < X.abs().amax(0).max() / X.abs().amax(0).median()


def test_gptq_matches_reference_and_beats_rtn():
    w = torch.randn(16, 48)
    X = torch.randn(256, 48) @ torch.randn(48, 48) * 0.3
    q = m.gptq(w, X, 4)
    assert torch.allclose(q, ref.gptq(w, X, 4), atol=1e-4)
    rtn = ref.fake_quant(w, 4, dim=0)
    assert (X @ q.T - X @ w.T).pow(2).mean() < (X @ rtn.T - X @ w.T).pow(2).mean()


def test_mxfp4():
    x = torch.randn(4, 64) * 3
    assert torch.allclose(m.mxfp4(x), ref.mx_quantize(x), atol=1e-6)
    block = m.mxfp4(x)[0, :32]
    scale = 2.0 ** math.ceil(math.log2(x[0, :32].abs().max().item() / 6))
    assert set((block.abs() / scale).tolist()) <= {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
