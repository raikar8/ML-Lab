import ast
import math
from pathlib import Path

import torch

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))


def test_param_groups():
    model = DecoderLM(ModelConfig(ffn="gelu", tie_embeddings=True))
    model.blocks[0].norm1.weight.requires_grad_(False)
    groups = m.param_groups(model, 0.1)
    assert [g["weight_decay"] for g in groups] == [0.1, 0.0]
    decay, nodecay = groups[0]["params"], groups[1]["params"]
    assert all(p.dim() >= 2 for p in decay) and all(p.dim() < 2 for p in nodecay)
    ids = [id(p) for p in decay + nodecay]
    assert len(ids) == len(set(ids))                                  # tied head/embedding counted once
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(ids) == expected
    assert any(p is model.embed.weight for p in decay)
    assert any(p is model.blocks[0].ffn.up.bias for p in nodecay)
    torch.optim.AdamW(groups, lr=1e-3)                                # valid optimiser groups


def test_lr_schedule():
    f = lambda s: m.lr_at(s, 1.0, 10, 110, 0.1)
    assert math.isclose(f(0), 0.1) and math.isclose(f(9), 1.0) and math.isclose(f(4), 0.5)
    assert math.isclose(f(10), 1.0) and math.isclose(f(60), 0.55) and math.isclose(f(110), 0.1) and f(500) == 0.1
    vals = [f(s) for s in range(10, 111)]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))       # monotone decay after warmup
    assert math.isclose(m.lr_at(0, 3e-3, 1, 100), 3e-3)              # warmup=1 → no warmup


def test_clip_matches_torch_and_is_from_scratch():
    torch.manual_seed(0)
    a, b = torch.nn.Linear(5, 7), torch.nn.Linear(5, 7)
    b.load_state_dict(a.state_dict())
    x = torch.randn(8, 5) * 10
    (a(x) ** 2).sum().backward(); (b(x) ** 2).sum().backward()
    mine = m.clip_grad_norm(list(a.parameters()), 1.0)
    ref = torch.nn.utils.clip_grad_norm_(list(b.parameters()), 1.0).item()
    assert math.isclose(mine, ref, rel_tol=1e-5) and mine > 1.0
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)
    total = math.sqrt(sum((p.grad ** 2).sum().item() for p in a.parameters()))
    assert math.isclose(total, 1.0, rel_tol=1e-4)
    small = torch.nn.Linear(2, 2); small.weight.grad = torch.full((2, 2), 0.1); small.bias.grad = None
    before = small.weight.grad.clone()
    assert math.isclose(m.clip_grad_norm(list(small.parameters()), 1.0), 0.2, rel_tol=1e-6)
    assert torch.equal(small.weight.grad, before)                     # under the threshold: untouched
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "clip_grad_norm_" for n in ast.walk(tree))
