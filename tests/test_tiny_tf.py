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


# ---------------------------------------------------------------- state space models
from tiny_tf import ssm  # noqa: E402
from tiny_tf import inference as inf  # noqa: E402


def test_scans_and_s4d_dual_modes():
    a, b = torch.rand(2, 17, 3), torch.randn(2, 17, 3)
    assert torch.allclose(ssm.linear_recurrence(a, b), ssm.parallel_scan(a, b), atol=1e-5)
    layer = ssm.S4DLayer(4, 8)
    u = torch.randn(2, 25, 4)
    assert torch.allclose(layer.forward_recurrent(u), layer.forward_conv(u), atol=1e-4)
    A_bar, B_bar = ssm.discretize_zoh(torch.tensor([-1.0]), torch.tensor([1.0]), torch.tensor([1e-4]))
    assert math.isclose(A_bar.item(), math.exp(-1e-4), rel_tol=1e-6) and math.isclose(B_bar.item(), 1e-4, rel_tol=1e-3)


def test_selective_scan_parallel_and_mamba_streaming():
    Bt, T, d, N = 2, 11, 3, 4
    x, delta = torch.randn(Bt, T, d), torch.rand(Bt, T, d)
    A, Bm, Cm, D = -torch.rand(d, N), torch.randn(Bt, T, N), torch.randn(Bt, T, N), torch.randn(d)
    assert torch.allclose(ssm.selective_scan(x, delta, A, Bm, Cm, D), ssm.selective_scan_parallel(x, delta, A, Bm, Cm, D),
                          atol=1e-5)
    for pattern in ("M", "MMMA"):
        model = DecoderLM(ModelConfig(n_layers=4, layer_pattern=pattern)).eval()
        assert full_vs_cached(model, torch.randint(0, 256, (2, 13)), splits=(4, 5, 9)) < 1e-4
    model = DecoderLM(ModelConfig(n_layers=2, layer_pattern="M")).eval()
    cache = model.new_cache()
    model(torch.randint(0, 256, (1, 50)), cache)
    size = cache[0].nbytes()
    model(torch.randint(0, 256, (1, 200)), cache)
    assert cache[0].nbytes() == size                           # constant-size state, unlike a KV cache


def test_ssd_duality_and_linear_attention_forms():
    x, a = torch.randn(2, 12, 3), torch.rand(2, 12) * 0.5 + 0.5
    B, C = torch.randn(2, 12, 4), torch.randn(2, 12, 4)
    assert torch.allclose(ssm.ssd_recurrent(x, a, B, C), ssm.ssd_quadratic(x, a, B, C), atol=1e-4)
    q, k, v = torch.randn(2, 9, 4), torch.randn(2, 9, 4), torch.randn(2, 9, 5)
    assert torch.allclose(ssm.linear_attention_recurrent(q, k, v), ssm.linear_attention_parallel(q, k, v), atol=1e-4)


def test_delta_rule_family_reductions():
    q, v = torch.randn(2, 10, 4), torch.randn(2, 10, 3)
    k = F.normalize(torch.randn(2, 10, 4), dim=-1)
    beta, alpha = torch.rand(2, 10), torch.rand(2, 10)
    dn = ssm.gated_delta_rule(q, k, v, beta)
    assert torch.allclose(ssm.gated_delta_rule(q, k, v, beta, alpha=torch.ones(2, 10)), dn, atol=1e-6)
    gdn = ssm.gated_delta_rule(q, k, v, beta, alpha=alpha)
    assert torch.allclose(ssm.gated_delta_rule(q, k, v, beta, channel_alpha=alpha[..., None].expand(2, 10, 4)), gdn,
                          atol=1e-6)
    assert torch.allclose(ssm.gated_delta_rule(q, k, v, torch.zeros(2, 10)), torch.zeros(2, 10, 3))
    # with β=1 and a single key repeated, the memory returns exactly the last value written (replacement)
    k1 = F.normalize(torch.ones(1, 3, 4), dim=-1)
    out = ssm.gated_delta_rule(k1, k1, torch.tensor([[[1.0], [5.0], [2.0]]]), torch.ones(1, 3))
    assert torch.allclose(out[0, :, 0], torch.tensor([1.0, 5.0, 2.0]), atol=1e-5)


# ---------------------------------------------------------------- inference engine
def test_paged_cache_and_prefix_sharing():
    model = DecoderLM(ModelConfig(attention="gqa", n_kv_heads=2)).eval()
    pool = inf.BlockAllocator(64, 4, 2, model.cfg.head_dim)
    cache = [inf.PagedKVCache(pool) for _ in model.blocks]
    idx = torch.randint(0, 256, (1, 11))
    inc = torch.cat([model(idx[:, :5], cache)] + [model(idx[:, i:i + 1], cache) for i in range(5, 11)], 1)
    assert torch.allclose(inc, model(idx), atol=1e-5) and pool.used() == 2 * 3
    forks = [c.fork() for c in cache]
    assert pool.used() == 6                                      # sharing allocates nothing
    a, b = model(idx[:, -1:], cache), model(idx[:, -1:], forks)
    assert torch.allclose(a, b) and pool.used() == 8             # copy-on-write of the shared partial block
    for c in cache + forks:
        c.free()
    assert pool.used() == 0


def test_continuous_batching_beats_static():
    reqs = [inf.Request(i, i // 2, 64, 8 + (i * 37) % 120) for i in range(40)]
    static = inf.simulate_batching(reqs, 8, continuous=False)
    cont = inf.simulate_batching(reqs, 8, continuous=True)
    assert static["finished"] == cont["finished"] == 40
    assert cont["throughput"] > static["throughput"] and cont["mean_latency"] < static["mean_latency"]


def test_kv_quantisation_and_flash_attention():
    x = torch.randn(4, 8, 64)
    qx, s = inf.quantize_kv(x)
    assert qx.dtype == torch.int8 and (inf.dequantize_kv(qx, s) - x).abs().max() <= s.max() / 2 + 1e-6
    q, k, v = (torch.randn(1, 2, 37, 8) for _ in range(3))
    p = torch.arange(37)
    assert torch.allclose(inf.flash_attention(q, k, v, block=8), sdpa(q, k, v, attention_mask(p, p)), atol=1e-5)
    hb = inf.attention_hbm_bytes(8192, 128, 256)
    assert hb["tiled"] < hb["naive"] / 3            # bigger tiles (more SRAM) → less HBM traffic


def test_speculative_sampling_preserves_target_distribution():
    g = torch.Generator().manual_seed(0)
    p_t, q_d = torch.softmax(torch.randn(6, generator=g), 0), torch.softmax(torch.randn(6, generator=g), 0)
    counts = torch.zeros(6)
    for _ in range(20000):
        x = torch.multinomial(q_d, 1, generator=g)
        counts[inf.speculative_step(p_t[None], q_d[None], x, p_t, g)[0]] += 1
    assert (counts / counts.sum() - p_t).abs().max() < 0.015
    assert math.isclose(inf.expected_tokens_per_round(0.8, 4), (1 - 0.8 ** 5) / 0.2)
    assert inf.matmul_intensity(1, 4096, 4096) < inf.H100_SXM.ridge < inf.matmul_intensity(2048, 4096, 4096)


# ---------------------------------------------------------------- compression & efficient fine-tuning
from tiny_tf import compress as cq  # noqa: E402
from torch import nn  # noqa: E402


def test_formats_order_and_fp4_grid():
    x = torch.randn(2000)
    errs = [(cq.cast(x, f) - x).abs().mean().item() for f in ("fp16", "bf16", "fp8_e4m3", "fp4_e2m1")]
    assert errs == sorted(errs)
    assert set(cq.cast(torch.linspace(-7, 7, 101), "fp4_e2m1").abs().tolist()) <= set(cq.FP4_E2M1.tolist())


def test_affine_quantisation_and_granularity():
    x = torch.randn(4, 64)
    for sym in (True, False):
        s, z = cq.quant_params(x, 8, sym)
        q = cq.quantize(x, s, z, 8, sym)
        assert (cq.dequantize(q, s, z) - x).abs().max() <= s / 2 + 1e-6
    s, z = cq.quant_params(torch.tensor([0.0, 1.0, 3.0]), 8, symmetric=False)
    assert cq.dequantize(cq.quantize(torch.tensor([0.0]), s, z, 8, False), s, z).item() == 0.0   # zero is exact
    w = torch.randn(8, 128) * torch.logspace(-2, 1, 8)[:, None]       # rows with very different ranges
    per_tensor = (cq.fake_quant(w, 4) - w).pow(2).mean()
    per_channel = (cq.fake_quant(w, 4, dim=0) - w).pow(2).mean()
    per_group = (cq.group_fake_quant(w, 4, 32) - w).pow(2).mean()
    assert per_group <= per_channel < per_tensor
    heavy = torch.cat([torch.randn(5000), torch.tensor([60.0])])
    assert (cq.fake_quant(heavy, 4, clip=cq.mse_clip(heavy, 4)) - heavy).pow(2).mean() < (cq.fake_quant(heavy, 4) - heavy).pow(2).mean()


def test_integer_only_linear_matches_rescaled_reference():
    X, w = torch.randn(64, 32), torch.randn(16, 32) * 0.1
    xs, _ = cq.quant_params(X, 8); ws, _ = cq.quant_params(w, 8)
    os_, _ = cq.quant_params(X @ w.T, 8)
    xq, wq = cq.quantize(X, xs, 0), cq.quantize(w, ws, 0)
    y = cq.int8_linear(xq, wq, xs, ws, os_)
    ref = torch.clamp(torch.round((xq @ wq.T) * (xs * ws / os_)), -128, 127)
    assert (y - ref).abs().max() <= 1 and (y * os_ - X @ w.T).abs().max() < 3 * os_
    m0, shift = cq.quantize_multiplier(0.3)
    assert abs(m0 / 2 ** shift - 0.3) < 1e-9


def test_ste_passes_gradients_and_qat_trains():
    x = torch.randn(10, requires_grad=True)
    cq.ste_fake_quant(x, 4).sum().backward()
    assert torch.allclose(x.grad, torch.ones(10))
    torch.manual_seed(0)
    layer = cq.QATLinear(8, 1, w_bits=4)
    X = torch.randn(256, 8); y = X @ torch.randn(8, 1)
    opt = torch.optim.Adam(layer.parameters(), 1e-2)
    for _ in range(300):
        loss = F.mse_loss(layer(X), y); opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.2 * y.var().item()


def test_llm_ptq_methods_beat_round_to_nearest():
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    X = torch.randn(256, 64) @ torch.randn(64, 64) * 0.3                 # correlated inputs
    ref = X @ w.T
    rtn = cq.fake_quant(w, 4, dim=0)
    assert (X @ cq.gptq(w, X, 4).T - ref).pow(2).mean() < (X @ rtn.T - ref).pow(2).mean()
    Xo = torch.randn(256, 64); Xo[:, 3] *= 50                           # one outlier channel
    wa, alpha = cq.awq_search(w, Xo, 4, 32)
    assert (Xo @ wa.T - Xo @ w.T).pow(2).mean() < (Xo @ cq.group_fake_quant(w, 4, 32).T - Xo @ w.T).pow(2).mean()
    xs, ws, _ = cq.smoothquant(Xo, w)
    assert torch.allclose(xs @ ws.T, Xo @ w.T, atol=1e-3) and xs.abs().max() < Xo.abs().max()
    H = cq.hadamard(64)
    assert torch.allclose(H @ H.T, torch.eye(64), atol=1e-5)
    assert (Xo @ H).abs().max() < Xo.abs().max()                         # rotation spreads the outlier
    assert (cq.nvfp4_quantize(w) - w).abs().mean() < (cq.mx_quantize(w) - w).abs().mean()


def test_pruning_masks():
    w = torch.randn(8, 16)
    assert abs(cq.magnitude_mask(w, 0.75).float().mean().item() - 0.25) < 0.02
    m24 = cq.two_four_mask(w)
    assert (m24.reshape(-1, 4).sum(1) == 2).all()
    assert cq.channel_mask(w, 3).sum() == 3
    X = torch.randn(100, 16); X[:, 0] *= 100                             # channel 0 carries huge activations
    wm = cq.wanda_mask(w, X, 0.5)
    assert wm[:, 0].all() and (wm.sum(1) == 8).all()                     # Wanda keeps it in every row


def test_distillation_and_low_rank():
    t = torch.randn(4, 10)
    assert cq.kd_loss(t.clone(), t) < 1e-6
    w = torch.randn(32, 6) @ torch.randn(6, 48)                          # exactly rank 6
    a, b = cq.svd_compress(w, 6)
    assert torch.allclose(a @ b, w, atol=1e-4) and (a.numel() + b.numel()) < w.numel()


def test_lora_qlora_dora():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    x = torch.randn(5, 32)
    ref = base(x).detach()
    lora = cq.LoRALinear(base, r=4)
    assert torch.allclose(lora(x), ref) and not base.weight.requires_grad
    with torch.no_grad():
        lora.B.normal_()
    out = lora(x)
    lora.merge(); assert torch.allclose(lora(x), out, atol=1e-5)
    lora.unmerge(); assert torch.allclose(lora(x), out, atol=1e-5) and torch.allclose(base(x), ref, atol=1e-5)
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert trainable == 4 * (32 + 16)
    q = cq.QLoRALinear(nn.Linear(64, 16), r=4)
    assert q.codes.dtype == torch.uint8 and q.codes.max() < 16
    codes, am = cq.nf4_quantize(torch.randn(1024 * 64), 64)
    dq = cq.double_dequantize(*cq.double_quantize(am))
    assert (dq - am).abs().max() < 0.02 * am.max()
    base2 = nn.Linear(32, 16)
    dora = cq.DoRALinear(base2, r=4)
    assert torch.allclose(dora(x), base2(x), atol=1e-5)


# ---- tiny_tf.train: the "Train a small LLM" track's library ------------------------------------------------------
def test_train_library_resume_is_exact_and_cli_runs(tmp_path):
    from tiny_tf import train as T
    data = torch.tensor(list(b"the quick brown fox jumps over the lazy dog. " * 60))
    tr_d, va_d = T.split(data)

    def run(stop=None):
        torch.manual_seed(0)
        model = T.init_gpt2(DecoderLM(ModelConfig(d_model=32, n_layers=1, n_heads=2)), 1)
        tr = T.Trainer(model, tr_d, va_d, T.TrainConfig(steps=12, batch=4, seq=16, warmup=3, eval_every=6, accum=2),
                       device="cpu")
        if stop:
            tr.fit(stop)
            state = tr.state_dict()
            torch.manual_seed(5)
            tr = T.Trainer(DecoderLM(ModelConfig(d_model=32, n_layers=1, n_heads=2)), tr_d, va_d, tr.cfg, device="cpu")
            tr.load_state_dict(state)
        return tr.fit().train_loss

    assert run() == run(stop=5)
    assert math.isclose(T.lr_at(0, 1.0, 4, 10), 0.25) and T.lr_at(99, 1.0, 4, 10, 0.1) == 0.1
    assert math.isclose(T.expected_init_loss(256), math.log(256))
    n, d = T.chinchilla_optimal(1.2e21)
    assert math.isclose(6 * n * d, 1.2e21) and math.isclose(d, 20 * n)
    f = tmp_path / "corpus.txt"
    f.write_text("hello world, this is a tiny corpus. " * 200, encoding="utf-8")
    T.main(["--data", str(f), "--steps", "4", "--batch", "2", "--seq", "16", "--d", "32", "--layers", "1",
            "--heads", "2", "--warmup", "1", "--out", str(tmp_path / "ck.pt"), "--sample", "hi"])
    assert (tmp_path / "ck.pt").exists()
    T.main(["--data", str(f), "--steps", "6", "--batch", "2", "--seq", "16", "--d", "32", "--layers", "1",
            "--heads", "2", "--warmup", "1", "--out", str(tmp_path / "ck.pt"), "--sample", "hi"])   # resumes 4 → 6
    assert torch.load(tmp_path / "ck.pt", weights_only=False)["step"] == 6
