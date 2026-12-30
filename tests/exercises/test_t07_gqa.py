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

from tiny_tf.attention import MultiHeadAttention as MHA
from tiny_tf.pos import RoPE


def test_only_one_method_overridden():
    assert set(vars(m.GroupedQueryAttention)) - {"__module__", "__qualname__", "__doc__", "__firstlineno__",
                                                 "__static_attributes__"} == {"kv_heads"}


def test_reduces_to_mha_and_mqa():
    cfg = ModelConfig(n_kv_heads=4)
    pos = RoPE(cfg)
    mha, gqa = MHA(cfg, pos), m.GroupedQueryAttention(cfg, pos)
    gqa.load_state_dict(mha.state_dict())
    x, p = torch.randn(2, 7, cfg.d_model), torch.arange(7)
    assert torch.allclose(gqa(x, p), mha(x, p), atol=1e-6)
    mqa = m.GroupedQueryAttention(ModelConfig(n_kv_heads=1), pos)
    assert mqa.wk.weight.shape == (cfg.head_dim, cfg.d_model)


def test_kv_bytes_ladder():
    ref = ModelConfig(d_model=4096, n_heads=32, n_layers=32)
    assert [m.kv_bytes_per_token(ref.with_(n_kv_heads=n)) / 1024 for n in (32, 8, 1)] == [512, 128, 16]


def test_mean_pool_conversion():
    cfg = ModelConfig(n_heads=4, n_kv_heads=4)
    pos = RoPE(cfg)
    mha = MHA(cfg, pos)
    with torch.no_grad():                                   # make heads within each group identical
        w = mha.wk.weight.view(4, cfg.head_dim, -1); w[1] = w[0]; w[3] = w[2]
        w = mha.wv.weight.view(4, cfg.head_dim, -1); w[1] = w[0]; w[3] = w[2]
    gqa = m.GroupedQueryAttention(cfg.with_(n_kv_heads=2), pos)
    sd = mha.state_dict()
    sd["wk.weight"] = m.mean_pool_kv(sd["wk.weight"], 4, 2)
    sd["wv.weight"] = m.mean_pool_kv(sd["wv.weight"], 4, 2)
    gqa.load_state_dict(sd)
    x, p = torch.randn(1, 5, cfg.d_model), torch.arange(5)
    assert torch.allclose(gqa(x, p), mha(x, p), atol=1e-5)     # exact when grouped heads were equal
