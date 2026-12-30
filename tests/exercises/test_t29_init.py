import math

import torch
import torch.nn.functional as F

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))


def test_expected_init_loss():
    assert math.isclose(m.expected_init_loss(256), math.log(256)) and math.isclose(m.expected_init_loss(2), math.log(2))


def test_init_stds_and_initial_loss():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=128, n_layers=8, n_heads=4)
    model = m.init_gpt2(DecoderLM(cfg), cfg.n_layers)
    b = model.blocks[3]
    assert abs(b.attn.wq.weight.std().item() - 0.02) < 0.002
    assert abs(b.attn.wo.weight.std().item() - 0.02 / 4) < 0.0006          # 1/sqrt(2·8) = 1/4
    assert abs(b.ffn.w2.weight.std().item() - 0.02 / 4) < 0.0006
    assert abs(b.ffn.w1.weight.std().item() - 0.02) < 0.002
    x, y = torch.randint(0, 256, (4, 32)), torch.randint(0, 256, (4, 32))   # random targets
    loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1)).item()
    assert abs(loss - math.log(256)) < 0.1                                    # near-uniform at init


def test_biases_zero_and_returns_model():
    torch.manual_seed(1)
    model = DecoderLM(ModelConfig(ffn="gelu"))
    out = m.init_gpt2(model, 2)
    assert out is model and torch.count_nonzero(model.blocks[0].ffn.up.bias) == 0


def test_missing_grads_finds_disconnected_parameters():
    torch.manual_seed(2)
    model = DecoderLM(ModelConfig())
    x = torch.randint(0, 256, (2, 8))
    model.loss(x, x).backward()
    assert m.missing_grads(model) == []
    model.extra = torch.nn.Linear(4, 4)                                       # created but never used
    assert set(m.missing_grads(model)) == {"extra.weight", "extra.bias"}
    model.extra.weight.grad = torch.full((4, 4), float("nan")); model.extra.bias.grad = torch.zeros(4)
    assert m.missing_grads(model) == ["extra.weight"]


def test_overfit_one_batch():
    torch.manual_seed(3)
    model = m.init_gpt2(DecoderLM(ModelConfig()), 2)
    x = torch.randint(0, 256, (2, 33))
    losses = m.overfit_one_batch(model, x[:, :-1], x[:, 1:], steps=200)
    assert len(losses) == 200 and losses[0] > 5.0 and losses[-1] < 0.5
