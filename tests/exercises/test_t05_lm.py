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


@pytest.mark.parametrize("kw", [{}, dict(pos="learned", norm="layernorm", ffn="gelu", prenorm=False)])
def test_matches_reference_model(kw):
    cfg = ModelConfig(**kw)
    ref = DecoderLM(cfg).eval()
    mine = m.TinyLM(cfg).eval()
    mine.load_state_dict(ref.state_dict())
    idx = torch.randint(0, 256, (2, 10))
    assert torch.allclose(mine(idx), ref(idx), atol=1e-5)
    assert mine.head.weight is mine.embed.weight


def test_cache_and_loss():
    mine = m.TinyLM(ModelConfig()).eval()
    idx = torch.randint(0, 256, (1, 9))
    c = mine.new_cache()
    inc = torch.cat([mine(idx[:, :6], c), mine(idx[:, 6:], c)], 1)
    assert torch.allclose(inc, mine(idx), atol=1e-5)
    loss = mine.loss(idx[:, :-1], idx[:, 1:])
    assert loss.ndim == 0 and 4.0 < loss.item() < 8.0          # near ln(256) ≈ 5.5 at initialisation


def test_overfit_one_batch():
    torch.manual_seed(0)
    mine = m.TinyLM(ModelConfig())
    for p in mine.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.02)
    idx = torch.randint(0, 256, (2, 33))
    opt = torch.optim.AdamW(mine.parameters(), lr=3e-3)
    for _ in range(150):
        loss = mine.loss(idx[:, :-1], idx[:, 1:]); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5


def test_sampling():
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
    assert m.sample(logits).item() == 0
    assert m.sample(logits, 1.0, top_k=1).item() == 0
    g = torch.Generator().manual_seed(0)
    draws = {m.sample(logits, 1.0, top_k=2, generator=g).item() for _ in range(200)}
    assert draws == {0, 1}
    g = torch.Generator().manual_seed(0)
    draws = {m.sample(logits, 1.0, top_p=0.5, generator=g).item() for _ in range(100)}
    assert draws == {0}                                          # token 0 alone has p ≈ 0.6 ≥ 0.5
