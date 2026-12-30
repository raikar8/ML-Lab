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



def test_online_update_equals_softmax_of_concatenation():
    s1, s2 = torch.randn(3, 5), torch.randn(3, 4) * 3
    v1, v2 = torch.randn(5, 2), torch.randn(4, 2)
    m0, l0, o0 = torch.full((3,), float("-inf")), torch.zeros(3), torch.zeros(3, 2)
    mm, ll, oo = m.online_softmax_update(*m.online_softmax_update(m0, l0, o0, s1, v1), s2, v2)
    ref = torch.softmax(torch.cat([s1, s2], -1), -1) @ torch.cat([v1, v2])
    assert torch.allclose(oo / ll[:, None], ref, atol=1e-5)


@pytest.mark.parametrize("T,block,causal", [(37, 8, True), (64, 16, True), (20, 32, True), (33, 8, False)])
def test_matches_standard_attention(T, block, causal):
    q, k, v = (torch.randn(1, 2, T, 8) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(m.flash_attention(q, k, v, block, causal), ref, atol=1e-5)
    assert not uses("scaled_dot_product_attention") and not uses("softmax")
