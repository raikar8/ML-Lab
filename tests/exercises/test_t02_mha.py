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

from tiny_tf.attention import MultiHeadAttention as Ref
from tiny_tf.cache import KVCache
from tiny_tf.pos import RoPE


def pair(**kw):
    cfg = ModelConfig(**kw)
    pos = RoPE(cfg)
    ref, mine = Ref(cfg, pos), m.MultiHeadAttention(cfg, pos)
    mine.load_state_dict(ref.state_dict())
    return cfg, ref, mine


def test_matches_reference():
    cfg, ref, mine = pair()
    x, p = torch.randn(2, 9, cfg.d_model), torch.arange(9)
    assert torch.allclose(mine(x, p), ref(x, p), atol=1e-6)
    assert isinstance(mine, __import__("tiny_tf").attention.Attention)


def test_shapes_and_split():
    cfg, _, mine = pair(n_heads=8)
    t = torch.randn(2, 5, cfg.d_model)
    assert mine.split(t, 8).shape == (2, 8, 5, cfg.head_dim)
    kv = torch.randn(2, 8, 5, cfg.head_dim)
    assert torch.equal(mine.expand_kv(kv), kv)


def test_cache_path():
    cfg, ref, mine = pair()
    x, p = torch.randn(1, 8, cfg.d_model), torch.arange(8)
    full = mine(x, p)
    c = KVCache()
    inc = torch.cat([mine(x[:, :5], p[:5], c), mine(x[:, 5:], p[5:], c)], 1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_subclass_hook():
    cfg = ModelConfig(n_kv_heads=2)

    class MyGQA(m.MultiHeadAttention):
        def kv_heads(self):
            return self.cfg.kv_heads

    a = MyGQA(cfg, RoPE(cfg))
    assert a.wk.out_features == 2 * cfg.head_dim
    assert a(torch.randn(1, 4, cfg.d_model), torch.arange(4)).shape == (1, 4, cfg.d_model)
