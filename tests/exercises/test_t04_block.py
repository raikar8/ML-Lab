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

from tiny_tf.block import Block as RefBlock
from tiny_tf.ffn import SwiGLU as RefSwiGLU
from tiny_tf.norm import RMSNorm as RefRMS


def test_rmsnorm():
    x = torch.randn(3, 16) * 5
    mine, ref = m.RMSNorm(16), RefRMS(16)
    assert torch.allclose(mine(x), ref(x), atol=1e-6)
    assert torch.allclose(mine(4 * x), mine(x), atol=1e-5)


def test_swiglu_matches_reference():
    cfg = ModelConfig()
    mine, ref = m.SwiGLU(cfg), RefSwiGLU(cfg)
    mine.load_state_dict(ref.state_dict())
    x = torch.randn(2, 5, cfg.d_model)
    assert torch.allclose(mine(x), ref(x), atol=1e-6)
    assert all(l.bias is None for l in (mine.w1, mine.w2, mine.w3))


@pytest.mark.parametrize("prenorm", [True, False])
def test_block_matches_reference(prenorm):
    cfg = ModelConfig(prenorm=prenorm)
    model = DecoderLM(cfg)
    ref = model.blocks[0]
    mine = m.Block(ref.attn, ref.ffn, ref.norm1, ref.norm2, prenorm)
    x, p = torch.randn(2, 6, cfg.d_model), torch.arange(6)
    assert torch.allclose(mine(x, p), ref(x, p), atol=1e-6)


def test_prenorm_identity_when_sublayers_output_zero():
    cfg = ModelConfig()
    ref = DecoderLM(cfg).blocks[0]
    torch.nn.init.zeros_(ref.attn.wo.weight); torch.nn.init.zeros_(ref.ffn.w2.weight)
    blk = m.Block(ref.attn, ref.ffn, m.RMSNorm(cfg.d_model), m.RMSNorm(cfg.d_model))
    x = torch.randn(1, 4, cfg.d_model)
    assert torch.allclose(blk(x, torch.arange(4)), x)
