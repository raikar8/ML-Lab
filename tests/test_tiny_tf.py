"""The reference transformer: every increment reduces to its parent when its new knob is switched off."""
import math

import pytest
import torch
import torch.nn.functional as F

from tiny_tf import DecoderLM, LoopedLM, ModelConfig
from tiny_tf.analysis import active_param_count, kv_bytes_per_token, param_count
from tiny_tf.attention import attention_mask, sdpa
from tiny_tf.block import Block
from tiny_tf.ffn import SwiGLU, TopKMoE
from tiny_tf.model import exit_distribution, sample
from tiny_tf.norm import LayerNorm, RMSNorm
from tiny_tf.pos import Sinusoidal, apply_rope
from tiny_tf.registry import ATTENTION

torch.manual_seed(0)


def full_vs_cached(model, idx, splits=(5, 9)):
    full = model(idx)
    cache, outs, prev = model.new_cache(), [], 0
    for s in list(splits) + [idx.shape[1]]:
        outs.append(model(idx[:, prev:s], cache)); prev = s
    return (full - torch.cat(outs, 1)).abs().max().item()


def test_sdpa_matches_torch_and_is_causal():
    q, k, v = (torch.randn(2, 3, 7, 8) for _ in range(3))
    pos = torch.arange(7)
    ours, w = sdpa(q, k, v, attention_mask(pos, pos), return_weights=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5) and torch.allclose(w.sum(-1), torch.ones(2, 3, 7))
    k2, v2 = k.clone(), v.clone(); k2[:, :, -1] += 5; v2[:, :, -1] += 5
    assert torch.allclose(sdpa(q, k2, v2, attention_mask(pos, pos))[:, :, :-1], ours[:, :, :-1], atol=1e-6)


def test_norms():
    x = torch.randn(4, 16)
    ln = LayerNorm(16)
    assert torch.allclose(ln(x), F.layer_norm(x, (16,)), atol=1e-5)
    xc = x - x.mean(-1, keepdim=True)
    assert torch.allclose(RMSNorm(16, eps=1e-5)(xc), LayerNorm(16, eps=1e-5)(xc), atol=1e-5)
    assert torch.allclose(RMSNorm(16)(3.0 * x), RMSNorm(16)(x), atol=1e-5)      # scale invariance


def test_sinusoidal_closed_form():
    pe = Sinusoidal(ModelConfig(d_model=8, n_heads=2)).pe
    assert math.isclose(pe[3, 0].item(), math.sin(3), abs_tol=1e-6)
    assert math.isclose(pe[3, 3].item(), math.cos(3 / 10_000 ** (2 / 8)), abs_tol=1e-6)


def test_rope_relative_and_norm_preserving():
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    def score(m, n):
        return (apply_rope(q, torch.tensor([m])) * apply_rope(k, torch.tensor([n]))).sum().item()
    assert math.isclose(score(5, 2), score(105, 102), rel_tol=1e-4, abs_tol=1e-4)
    assert torch.allclose(apply_rope(q, torch.tensor([37])).norm(), q.norm(), atol=1e-5)


@pytest.mark.parametrize("kw", [{}, dict(attention="gqa", n_kv_heads=2), dict(attention="gqa", n_kv_heads=1),
                                dict(attention="swa", window=4), dict(attention="mla"), dict(ffn="moe"),
                                dict(ffn="moe", router="aux_free", n_shared_experts=1), dict(qk_norm=True),
                                dict(pos="learned", norm="layernorm", ffn="gelu", prenorm=False)])
def test_kv_cache_decode_equals_full_forward(kw):
    m = DecoderLM(ModelConfig(**kw)).eval()
    assert full_vs_cached(m, torch.randint(0, 256, (2, 14))) < 1e-4


def test_gqa_reduces_to_mha_and_shares_weights():
    mha = DecoderLM(ModelConfig()).eval()
    gqa = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=4)).eval()
    swa = DecoderLM(ModelConfig(attention="swa", n_kv_heads=4, window=64)).eval()
    gqa.load_state_dict(mha.state_dict()); swa.load_state_dict(mha.state_dict())    # same parameter layout
    idx = torch.randint(0, 256, (2, 12))
    assert torch.allclose(mha(idx), gqa(idx), atol=1e-6) and torch.allclose(mha(idx), swa(idx), atol=1e-6)
    assert ATTENTION.get("swa").__mro__[1] is ATTENTION.get("gqa")


def test_kv_bytes_ladder():
    base = ModelConfig(d_model=4096, n_heads=32, n_layers=32)
    mha, gqa, mqa = (kv_bytes_per_token(base.with_(attention=a, n_kv_heads=n)) for a, n in
                     (("mha", None), ("gqa", 8), ("gqa", 1)))
    mla = kv_bytes_per_token(base.with_(attention="mla", d_latent=512, d_rope=64))
    assert (mha, gqa, mqa, mla) == (512 * 1024, 128 * 1024, 16 * 1024, 36 * 1024)


def test_swa_window_masks_and_rolling_cache_is_bounded():
    m = DecoderLM(ModelConfig(attention="swa", window=4)).eval()
    cache = m.new_cache()
    m(torch.randint(0, 256, (1, 10)), cache)
    for _ in range(10):
        m(torch.randint(0, 256, (1, 1)), cache)
    assert len(cache[0]) <= 4
    mask = attention_mask(torch.arange(6), torch.arange(6), window=3)
    assert mask.sum(-1).tolist() == [1, 2, 3, 3, 3, 3]


def test_moe_reductions():
    cfg = ModelConfig(ffn="moe", n_experts=1, top_k=1, d_ff=32)
    moe, dense = TopKMoE(cfg), SwiGLU(cfg, 32)
    dense.load_state_dict(moe.experts[0].state_dict())
    x = torch.randn(3, 5, cfg.d_model)
    assert torch.allclose(moe(x), dense(x), atol=1e-6)
    cfg4 = ModelConfig(ffn="moe", n_experts=4, top_k=2, d_ff=32)
    moe4 = TopKMoE(cfg4)
    for e in moe4.experts[1:]:
        e.load_state_dict(moe4.experts[0].state_dict())
    one = SwiGLU(cfg4, 32); one.load_state_dict(moe4.experts[0].state_dict())
    assert torch.allclose(moe4(x), one(x), atol=1e-5)                   # identical experts = one expert
    torch.nn.init.zeros_(moe4.router.weight)                               # uniform router
    moe4(x)
    assert math.isclose(moe4.aux_loss.item(), 1.0, rel_tol=1e-5)


def test_aux_free_bias_balances_load():
    cfg = ModelConfig(ffn="moe", n_experts=4, top_k=1, router="aux_free", d_ff=16)
    moe = TopKMoE(cfg)
    with torch.no_grad():
        moe.router.weight[0] += 2.0                                       # expert 0 is favoured by every token
    x = torch.randn(512, cfg.d_model).abs()
    moe(x); before = moe.last_load.std().item()
    for _ in range(300):
        moe(x); moe.update_bias(0.01)
    assert moe.last_load.std().item() < 0.5 * before


def test_mla_absorbed_equals_naive_and_cache_is_small():
    m = DecoderLM(ModelConfig(attention="mla", d_latent=16, d_rope=8)).eval()
    attn = m.blocks[0].attn
    x, pos = torch.randn(2, 9, 64), torch.arange(9)
    assert torch.allclose(attn(x, pos), attn(x, pos, absorbed=True), atol=1e-5)
    cache = attn.new_cache(); attn(x, pos, cache)
    assert cache.k.shape == (2, 9, 16) and cache.v.shape == (2, 9, 8)


def test_prenorm_block_with_zero_weights_is_identity():
    cfg = ModelConfig()
    blk = Block.from_config(cfg, DecoderLM(cfg).pos)
    for p in list(blk.attn.wo.parameters()) + list(blk.ffn.w2.parameters()):
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 5, cfg.d_model)
    assert torch.allclose(blk(x, torch.arange(5)), x)


def test_looped_reductions():
    cfg = ModelConfig(n_prelude=1, n_core=1, n_coda=1, n_loops=1, inject_input=False)
    looped = LoopedLM(cfg).eval()
    plain = DecoderLM(cfg.with_(n_layers=3)).eval()
    sd = {}
    for i, part in enumerate(["prelude", "core", "coda"]):
        for k, v in getattr(looped, part)[0].state_dict().items():
            sd[f"blocks.{i}.{k}"] = v
    sd.update({k: v for k, v in looped.state_dict().items() if k.split(".")[0] in ("embed", "norm", "head")})
    plain.load_state_dict(sd)
    idx = torch.randint(0, 256, (2, 8))
    assert torch.allclose(looped(idx), plain(idx), atol=1e-5)
    deep = LoopedLM(cfg.with_(n_loops=4, inject_input=True)).eval()
    assert param_count(deep) == param_count(LoopedLM(cfg.with_(n_loops=1, inject_input=True)))
    _, probs = deep(idx, return_exit=True)
    assert torch.allclose(probs.sum(0), torch.ones(2, 8), atol=1e-6)
    assert full_vs_cached(deep, idx, splits=(3,)) < 1e-4
    lam = [torch.full((2,), 0.5)] * 3
    assert exit_distribution(lam)[:, 0].tolist() == [0.5, 0.25, 0.25]


def test_overfit_one_batch_and_sampling():
    torch.manual_seed(1)
    m = DecoderLM(ModelConfig(n_layers=2))
    idx = torch.randint(0, 256, (4, 33))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = m.loss(idx[:, :-1], idx[:, 1:])
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert first > 5.0 and loss.item() < 0.5           # starts near ln(256) ≈ 5.5
    logits = torch.randn(3, 50)
    assert torch.equal(sample(logits, 1.0, top_k=1), logits.argmax(-1, keepdim=True))
    moe = DecoderLM(ModelConfig(ffn="moe", n_experts=8, top_k=2))
    assert active_param_count(moe) < param_count(moe)
