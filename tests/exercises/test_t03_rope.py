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

from tiny_tf.pos import apply_rope as ref_rope


def test_rotate_half():
    x = torch.arange(6.0)
    assert m.rotate_half(x).tolist() == [-3.0, -4.0, -5.0, 0.0, 1.0, 2.0]


def test_matches_reference_and_identity_at_zero():
    x = torch.randn(2, 3, 7, 16)
    p = torch.arange(7)
    assert torch.allclose(m.apply_rope(x, p), ref_rope(x, p), atol=1e-6)
    assert torch.allclose(m.apply_rope(x, torch.zeros(7, dtype=torch.long)), x, atol=1e-6)


def test_relative_position_property():
    q, k = torch.randn(1, 16), torch.randn(1, 16)
    s = lambda a, b: (m.apply_rope(q, torch.tensor([a])) * m.apply_rope(k, torch.tensor([b]))).sum().item()
    assert abs(s(9, 4) - s(109, 104)) < 1e-3 and abs(s(0, 0) - (q * k).sum().item()) < 1e-5
    assert torch.allclose(m.apply_rope(q, torch.tensor([50])).norm(), q.norm(), atol=1e-5)


def test_rope_module_in_a_model():
    model = DecoderLM(ModelConfig())
    model.pos = m.RoPE(model.cfg)
    for b in model.blocks:
        b.attn.pos = model.pos
    assert model(torch.randint(0, 256, (1, 6))).shape == (1, 6, 256)
