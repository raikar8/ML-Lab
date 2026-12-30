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

import math

from tiny_tf.ssm import S4DLayer


def test_zoh_limits():
    A_bar, B_bar = m.discretize_zoh(torch.tensor([-2.0], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64), torch.tensor([1e-5], dtype=torch.float64))
    assert math.isclose(B_bar.item(), 1e-5, rel_tol=1e-3)                    # small Δ: B̄ ≈ Δ·B
    A_bar, B_bar = m.discretize_zoh(torch.tensor([-2.0]), torch.tensor([1.0]), torch.tensor([50.0]))
    assert A_bar.item() < 1e-6 and math.isclose(B_bar.item(), 0.5, rel_tol=1e-5)   # large Δ: steady state −B/A


def test_two_modes_agree_and_match_reference():
    layer = S4DLayer(3, 8)
    A_bar, B_bar = layer.discrete()
    u = torch.randn(2, 30, 3)
    with torch.no_grad():
        K = m.ssm_kernel(A_bar, B_bar, layer.C, 30)
        assert torch.allclose(K, layer.kernel(30), atol=1e-6)
        rec = m.ssm_recurrent(A_bar, B_bar, layer.C, layer.D, u)
        conv = m.ssm_conv(K, layer.D, u)
        assert torch.allclose(rec, conv, atol=1e-4) and torch.allclose(conv, layer.forward_conv(u), atol=1e-4)


def test_conv_is_linear_not_circular():
    K = torch.zeros(1, 8); K[0, 7] = 1.0                                    # pure delay of 7 samples
    u = torch.zeros(1, 8, 1); u[0, 3, 0] = 1.0
    y = m.ssm_conv(K, torch.zeros(1), u)
    assert y.abs().max() < 1e-6, "a circular convolution would wrap the impulse around to t=2"
