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


def setup():
    model = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=2)).eval()
    pool = m.BlockPool(32, 4, 2, model.cfg.head_dim)
    return model, pool, [m.PagedCache(pool) for _ in model.blocks]


def test_same_logits_as_full_forward_and_block_count():
    model, pool, cache = setup()
    idx = torch.randint(0, 256, (1, 10))
    inc = torch.cat([model(idx[:, :6], cache)] + [model(idx[:, i:i + 1], cache) for i in range(6, 10)], 1)
    assert torch.allclose(inc, model(idx), atol=1e-5)
    assert pool.used() == 2 * 3 and len(cache[0]) == 10 and cache[0].next_position() == 10


def test_fork_shares_then_copies_on_write_and_frees():
    model, pool, cache = setup()
    idx = torch.randint(0, 256, (1, 6))
    model(idx, cache)
    forks = [c.fork() for c in cache]
    assert pool.used() == 4
    a = model(idx[:, -1:], cache); b = model(idx[:, -1:], forks)
    assert torch.allclose(a, b) and pool.used() == 6
    for c in cache + forks:
        c.free()
    assert pool.used() == 0


def test_pool_exhaustion():
    pool = m.BlockPool(1, 2, 1, 4)
    pool.allocate()
    with pytest.raises(MemoryError):
        pool.allocate()
