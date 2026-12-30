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

import time


def test_cache_bookkeeping():
    c = m.KVCache()
    assert len(c) == 0 and c.next_position() == 0
    k = torch.randn(1, 2, 3, 4)
    c.update(k, k, torch.arange(3)); c.update(k[:, :, :1], k[:, :, :1], torch.tensor([3]))
    assert len(c) == 4 and c.next_position() == 4 and c.k.shape == (1, 2, 4, 4)


def test_plugs_into_reference_model_and_matches_full_forward():
    model = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=2)).eval()
    idx = torch.randint(0, 256, (2, 12))
    cache = [m.KVCache() for _ in model.blocks]
    inc = torch.cat([model(idx[:, :7], cache)] + [model(idx[:, i:i + 1], cache) for i in range(7, 12)], 1)
    assert torch.allclose(inc, model(idx), atol=1e-5)


def test_generate_same_with_and_without_cache_and_faster():
    torch.manual_seed(0)
    model = DecoderLM(ModelConfig(n_layers=3, d_model=96, n_heads=4)).eval()
    prompt = torch.randint(0, 256, (1, 64))
    t0 = time.perf_counter(); a = m.generate(model, prompt, 40, use_cache=True); t_c = time.perf_counter() - t0
    t0 = time.perf_counter(); b = m.generate(model, prompt, 40, use_cache=False); t_n = time.perf_counter() - t0
    assert torch.equal(a, b) and a.shape == (1, 104)
    assert t_c < t_n
