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


def test_lora_starts_at_base_merges_and_counts():
    base = nn.Linear(32, 16)
    x = torch.randn(4, 32)
    before = base(x).detach()
    lora = m.LoRALinear(base, r=4, alpha=8)
    assert torch.allclose(lora(x), before) and not base.weight.requires_grad
    assert sum(p.numel() for p in lora.parameters() if p.requires_grad) == 4 * (32 + 16)
    with torch.no_grad():
        lora.B.normal_()
    out = lora(x)
    lora.merge(); assert lora.merged and torch.allclose(lora(x), out, atol=1e-5)
    lora.unmerge(); assert torch.allclose(base(x), before, atol=1e-5) and torch.allclose(lora(x), out, atol=1e-5)


def test_lora_learns_a_low_rank_update():
    torch.manual_seed(0)
    base = nn.Linear(32, 32)
    X = torch.randn(512, 32)
    Y = base(X).detach() + X @ (torch.randn(32, 2) @ torch.randn(2, 32) * 0.2).T
    lora = m.LoRALinear(base, r=2, alpha=2)
    opt = torch.optim.Adam([lora.A, lora.B], 1e-2)
    for _ in range(400):
        loss = F.mse_loss(lora(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 1e-3


def test_nf4_matches_reference():
    w = torch.randn(32, 64)
    c, a = m.nf4_quantize(w)
    rc, ra = ref.nf4_quantize(w)
    assert torch.equal(c, rc) and torch.allclose(a, ra)
    assert c.dtype == torch.uint8 and c.max() < 16
    assert (m.nf4_dequantize(c, a, w.shape) - w).abs().mean() < 0.15


def test_dora_reduces_to_base():
    base = nn.Linear(16, 8)
    x = torch.randn(3, 16)
    d = m.DoRALinear(base, r=2)
    assert isinstance(d, m.LoRALinear) and torch.allclose(d(x), base(x), atol=1e-5)
