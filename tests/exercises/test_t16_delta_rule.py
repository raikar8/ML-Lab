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

from tiny_tf.ssm import gated_delta_rule as ref, linear_attention_parallel


def data(T=12):
    q, v = torch.randn(2, T, 4), torch.randn(2, T, 3)
    k = F.normalize(torch.randn(2, T, 4), dim=-1)
    return q, k, v, torch.rand(2, T), torch.rand(2, T) * 0.5 + 0.5


def test_linear_attention_parallel_form():
    q, k, v, *_ = data()
    assert torch.allclose(m.linear_attention(q, k, v), linear_attention_parallel(q, k, v), atol=1e-4)


def test_family_matches_reference_and_reduces():
    q, k, v, beta, alpha = data()
    assert torch.allclose(m.delta_rule(q, k, v, beta), ref(q, k, v, beta), atol=1e-5)
    assert torch.allclose(m.gated_delta_rule(q, k, v, beta, alpha), ref(q, k, v, beta, alpha=alpha), atol=1e-5)
    assert torch.allclose(m.gated_delta_rule(q, k, v, beta, torch.ones_like(alpha)), m.delta_rule(q, k, v, beta),
                          atol=1e-6)
    ch = alpha[..., None].expand(2, 12, 4)
    assert torch.allclose(m.kda(q, k, v, beta, ch), m.gated_delta_rule(q, k, v, beta, alpha), atol=1e-6)


def test_delta_rule_replaces_instead_of_adding():
    k1 = F.normalize(torch.ones(1, 3, 4), dim=-1)
    v = torch.tensor([[[1.0], [5.0], [2.0]]])
    assert torch.allclose(m.delta_rule(k1, k1, v, torch.ones(1, 3))[0, :, 0], torch.tensor([1.0, 5.0, 2.0]), atol=1e-5)
    assert torch.allclose(m.linear_attention(k1, k1, v)[0, :, 0], torch.tensor([1.0, 6.0, 8.0]), atol=1e-5)
