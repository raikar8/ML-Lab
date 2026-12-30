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

from tiny_tf.attention import GroupedQueryAttention
from tiny_tf.pos import RoPE


def test_window_ge_T_equals_full_and_validation():
    cfg = ModelConfig(window=64, n_kv_heads=2)
    pos = RoPE(cfg)
    full, swa = GroupedQueryAttention(cfg, pos), m.SlidingWindowAttention(cfg, pos)
    swa.load_state_dict(full.state_dict())
    x, p = torch.randn(1, 10, cfg.d_model), torch.arange(10)
    assert torch.allclose(swa(x, p), full(x, p), atol=1e-6)
    with pytest.raises(ValueError):
        m.SlidingWindowAttention(ModelConfig(), pos)


def test_decode_with_rolling_cache_matches_full_and_is_bounded():
    cfg = ModelConfig(window=4)
    pos = RoPE(cfg)
    attn = m.SlidingWindowAttention(cfg, pos)
    x, p = torch.randn(1, 20, cfg.d_model), torch.arange(20)
    full = attn(x, p)
    cache = attn.new_cache()
    assert isinstance(cache, m.RollingKVCache)
    outs = [attn(x[:, :6], p[:6], cache)]
    for i in range(6, 20):
        outs.append(attn(x[:, i:i + 1], p[i:i + 1], cache))
        assert len(cache) <= 4
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5)
