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

from tiny_tf.ffn import SwiGLU, TopKMoE as Ref


def test_matches_reference_both_routers():
    for router in ("softmax_aux", "aux_free"):
        cfg = ModelConfig(ffn="moe", n_experts=6, top_k=2, n_shared_experts=1, router=router, d_ff=24)
        ref, mine = Ref(cfg), m.TopKMoE(cfg)
        mine.load_state_dict(ref.state_dict())
        x = torch.randn(3, 7, cfg.d_model)
        assert torch.allclose(mine(x), ref(x), atol=1e-5)
        assert torch.allclose(mine.aux_loss, ref.aux_loss, atol=1e-6) and torch.equal(mine.last_load, ref.last_load)


def test_reductions():
    cfg = ModelConfig(ffn="moe", n_experts=1, top_k=1, d_ff=32)
    moe, dense = m.TopKMoE(cfg), SwiGLU(cfg, 32)
    dense.load_state_dict(moe.experts[0].state_dict())
    x = torch.randn(4, cfg.d_model)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)
    cfg4 = ModelConfig(ffn="moe", n_experts=4, top_k=2, d_ff=32)
    moe4 = m.TopKMoE(cfg4)
    torch.nn.init.zeros_(moe4.router.weight)
    moe4(torch.randn(64, cfg4.d_model))
    assert abs(moe4.aux_loss.item() - 1.0) < 1e-5            # a uniform router minimises the Switch aux loss


def test_bias_only_changes_selection_and_balances():
    cfg = ModelConfig(ffn="moe", n_experts=4, top_k=1, router="aux_free", d_ff=16)
    moe = m.TopKMoE(cfg)
    x = torch.randn(256, cfg.d_model)
    with torch.no_grad():
        moe.router.weight[0] += 1.5
    moe(x); before = moe.last_load.std().item()
    for _ in range(300):
        moe(x); moe.update_bias(0.01)
    assert moe.last_load.std().item() < 0.5 * before
    w, idx, scores = moe.route(x[:5])
    assert torch.allclose(w, scores.gather(-1, idx) / scores.gather(-1, idx).sum(-1, keepdim=True))
