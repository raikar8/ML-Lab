import math

import torch

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))


def test_evaluate_fixed_windows_no_grad_and_mode():
    torch.manual_seed(0)
    model = DecoderLM(ModelConfig(d_model=32, n_layers=1, n_heads=2))
    data = torch.randint(0, 256, (3000,), generator=torch.Generator().manual_seed(1))
    model.train()
    a = m.evaluate(model, data, 4, 16)
    b = m.evaluate(model, data, 4, 16)
    assert a == b and model.training                                  # same windows; train mode restored
    assert abs(a - math.log(256)) < 0.2
    model.eval()
    m.evaluate(model, data, 4, 16)
    assert not model.training
    assert all(p.grad is None for p in model.parameters())            # no graph, no gradients
    assert m.evaluate(model, data, 4, 16, seed=5) != a


def test_metrics():
    assert math.isclose(m.perplexity(math.log(256)), 256.0)
    assert math.isclose(m.bits_per_byte(math.log(2)), 1.0)
    assert math.isclose(m.bits_per_byte(math.log(16), bytes_per_token=4.0), 1.0)


def test_overfitting_detector():
    train = [5, 4, 3, 2.5, 2.2, 2.0, 1.8, 1.6]
    val = [5, 4.1, 3.2, 3.0, 3.1, 3.3, 3.6, 3.9]
    assert m.overfitting(train, val) == 3                              # best val at index 3, then 3 rises
    assert m.overfitting(train, [5, 4, 3, 2.9, 2.8, 2.7, 2.6, 2.5]) is None
    assert m.overfitting(train, [5, 4, 3, 3.1, 3.0, 3.2, 3.1, 3.3]) is None   # noise, never 3 in a row
