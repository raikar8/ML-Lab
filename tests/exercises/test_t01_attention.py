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


def test_mask():
    p = torch.arange(5)
    assert m.attention_mask(p, p).tolist() == torch.tril(torch.ones(5, 5, dtype=torch.bool)).tolist()
    assert m.attention_mask(p, p, window=2).sum(-1).tolist() == [1, 2, 2, 2, 2]
    q = torch.tensor([7]); k = torch.arange(8)
    assert m.attention_mask(q, k).tolist() == [[True] * 8]          # a cached decode step sees everything before it


def test_sdpa_matches_torch():
    q, k, v = (torch.randn(2, 3, 6, 8) for _ in range(3))
    p = torch.arange(6)
    assert torch.allclose(m.sdpa(q, k, v, m.attention_mask(p, p)),
                          F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)
    assert torch.allclose(m.sdpa(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-5)
    assert not uses("scaled_dot_product_attention")


def test_causality_and_scale():
    q, k, v = (torch.randn(1, 2, 7, 4) for _ in range(3))
    p = torch.arange(7)
    base = m.sdpa(q, k, v, m.attention_mask(p, p))
    k2, v2 = k.clone(), v.clone(); k2[..., -1, :] = 9; v2[..., -1, :] = 9
    assert torch.allclose(m.sdpa(q, k2, v2, m.attention_mask(p, p))[..., :-1, :], base[..., :-1, :], atol=1e-6)
    sharp = m.sdpa(q, k, v, scale=10.0)
    assert not torch.allclose(sharp, m.sdpa(q, k, v), atol=1e-3)
