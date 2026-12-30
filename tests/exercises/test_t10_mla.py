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

from tiny_tf.attention import MultiHeadLatentAttention as Ref
from tiny_tf.pos import RoPE


def build(**kw):
    cfg = ModelConfig(attention="mla", d_latent=16, d_rope=8, **kw)
    pos = RoPE(cfg)
    ref, mine = Ref(cfg, pos), m.MultiHeadLatentAttention(cfg, pos)
    mine.load_state_dict(ref.state_dict())
    return cfg, ref, mine


def test_matches_reference_and_absorbed():
    cfg, ref, mine = build()
    x, p = torch.randn(2, 9, cfg.d_model), torch.arange(9)
    assert torch.allclose(mine(x, p), ref(x, p), atol=1e-5)
    assert torch.allclose(mine(x, p, absorbed=True), mine(x, p), atol=1e-5)


def test_latent_cache_is_small_and_correct():
    cfg, _, mine = build()
    x, p = torch.randn(1, 10, cfg.d_model), torch.arange(10)
    full = mine(x, p)
    c = mine.new_cache()
    assert isinstance(c, m.LatentCache)
    inc = torch.cat([mine(x[:, :6], p[:6], c)] + [mine(x[:, i:i + 1], p[i:i + 1], c, absorbed=True)
                                                  for i in range(6, 10)], 1)
    assert torch.allclose(inc, full, atol=1e-5)
    assert c.k.shape == (1, 10, 16) and c.v.shape == (1, 10, 8)
