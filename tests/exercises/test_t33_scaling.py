import math

import torch

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))


def test_count_params_tied_and_embedding():
    tied = DecoderLM(ModelConfig(tie_embeddings=True))
    untied = DecoderLM(ModelConfig(tie_embeddings=False))
    total_tied = sum(p.numel() for p in {id(p): p for p in tied.parameters()}.values())
    assert m.count_params(tied, non_embedding=False) == total_tied
    assert m.count_params(tied) == total_tied - 256 * 64
    assert m.count_params(untied, non_embedding=False) == m.count_params(tied, non_embedding=False) + 256 * 64
    assert m.count_params(untied) == m.count_params(tied) + 256 * 64     # the untied head is not an embedding


def test_active_params_moe():
    dense = DecoderLM(ModelConfig())
    assert m.active_params(dense) == m.count_params(dense)
    moe = DecoderLM(ModelConfig(ffn="moe", n_experts=8, top_k=2))
    per_expert = sum(p.numel() for p in moe.blocks[0].ffn.experts[0].parameters())
    assert m.active_params(moe) == m.count_params(moe) - 2 * 6 * per_expert   # 2 layers × 6 unused experts


def test_flops_and_chinchilla():
    assert m.train_flops(1e9, 2e10) == 1.2e20
    n, d = m.chinchilla_optimal(1e22)
    assert math.isclose(6 * n * d, 1e22, rel_tol=1e-9) and math.isclose(d / n, 20.0)
    assert 8e9 < n < 1e10
    n2, d2 = m.chinchilla_optimal(4e22)
    assert math.isclose(n2 / n, 2.0)                                       # 4× compute → 2× params and 2× tokens


def test_power_law_fit():
    x = [1e5, 3e5, 1e6, 3e6, 1e7]
    y = [7.0 * v ** -0.08 for v in x]
    a, alpha = m.fit_power_law(x, y)
    assert math.isclose(a, 7.0, rel_tol=1e-6) and math.isclose(alpha, 0.08, rel_tol=1e-6)
    g = torch.Generator().manual_seed(0)
    noisy = [v * (1 + 0.01 * float(torch.randn(1, generator=g))) for v in y]
    a2, alpha2 = m.fit_power_law(x, noisy)
    assert abs(alpha2 - 0.08) < 0.01
