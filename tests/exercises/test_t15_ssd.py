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

from tiny_tf.ssm import ssd_recurrent as ref


def test_decay_matrix():
    a = torch.tensor([[0.5, 0.5, 0.5]])
    assert torch.allclose(m.decay_matrix(a)[0], torch.tensor([[1, 0, 0], [0.5, 1, 0], [0.25, 0.5, 1.0]]))


def test_two_forms_agree():
    x, a = torch.randn(2, 15, 3), torch.rand(2, 15) * 0.4 + 0.6
    B, C = torch.randn(2, 15, 4), torch.randn(2, 15, 4)
    r = m.ssd_recurrent(x, a, B, C)
    assert torch.allclose(r, ref(x, a, B, C), atol=1e-5)
    assert torch.allclose(m.ssd_quadratic(x, a, B, C), r, atol=1e-4)
    ones = torch.ones(2, 15)                                    # no decay: plain causal linear attention
    lin = ((C @ B.transpose(1, 2)) * torch.tril(torch.ones(15, 15))) @ x
    assert torch.allclose(m.ssd_quadratic(x, ones, B, C), lin, atol=1e-4)
