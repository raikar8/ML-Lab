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



def test_ste_gradient_and_grid():
    x = torch.randn(20, requires_grad=True)
    y = m.fake_quant_ste(x, 3)
    assert len(torch.unique(y.detach())) <= 8
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones(20))


def test_qat_learns_and_exports():
    torch.manual_seed(0)
    layer = m.QATLinear(8, 1, bits=4)
    assert isinstance(layer, nn.Linear)
    X = torch.randn(512, 8); y = X @ torch.randn(8, 1)
    opt = torch.optim.Adam(layer.parameters(), 1e-2)
    for _ in range(300):
        loss = F.mse_loss(layer(X), y); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2 * y.var().item()
    q, s = m.export_int(layer)
    assert q.dtype == torch.int8 and q.abs().max() <= 8
    assert torch.allclose(F.linear(X, q.float() * s, layer.bias), layer(X), atol=1e-5)
