import inspect

import numpy as np
import torch

from helpers import key_of, load

m = load(key_of(__file__))
rng = np.random.default_rng(6)


def test_no_autograd_in_solution():
    src = inspect.getsource(m)
    assert "import torch" not in src and "torch." not in src


def test_numerical_grad():
    x = rng.normal(size=(3, 4))
    g = m.numerical_grad(lambda z: float((z ** 3).sum()), x.copy())
    assert np.allclose(g, 3 * x ** 2, atol=1e-6)


def test_layernorm_forward_matches_torch():
    x, gamma, beta = rng.normal(size=(5, 8)), rng.normal(size=8), rng.normal(size=8)
    y, _ = m.layernorm_forward(x, gamma, beta)
    ref = torch.nn.functional.layer_norm(torch.tensor(x), (8,), torch.tensor(gamma), torch.tensor(beta), eps=1e-5)
    assert np.allclose(y, ref.numpy(), atol=1e-10)


def test_layernorm_backward():
    x, gamma, beta, dy = rng.normal(size=(4, 6)), rng.normal(size=6), rng.normal(size=6), rng.normal(size=(4, 6))
    _, cache = m.layernorm_forward(x, gamma, beta)
    dx, dgamma, dbeta = m.layernorm_backward(dy, cache)
    loss = lambda **kw: float((m.layernorm_forward(kw.get("x", x), kw.get("g", gamma), kw.get("b", beta))[0] * dy).sum())
    assert np.allclose(dx, m.numerical_grad(lambda z: loss(x=z), x.copy()), atol=1e-6)
    assert np.allclose(dgamma, m.numerical_grad(lambda z: loss(g=z), gamma.copy()), atol=1e-6)
    assert np.allclose(dbeta, m.numerical_grad(lambda z: loss(b=z), beta.copy()), atol=1e-6)
    assert np.allclose(dx.sum(-1), 0, atol=1e-10)                 # shifting a row doesn't change LayerNorm


def test_rmsnorm_forward_and_backward():
    x, gamma, dy = rng.normal(size=(4, 6)), rng.normal(size=6), rng.normal(size=(4, 6))
    y, cache = m.rmsnorm_forward(x, gamma)
    xt = torch.tensor(x, requires_grad=True); gt = torch.tensor(gamma, requires_grad=True)
    yt = gt * xt / torch.sqrt((xt * xt).mean(-1, keepdim=True) + 1e-6)
    (yt * torch.tensor(dy)).sum().backward()
    dx, dgamma = m.rmsnorm_backward(dy, cache)
    assert np.allclose(y, yt.detach().numpy()) and np.allclose(dx, xt.grad.numpy()) and np.allclose(dgamma, gt.grad.numpy())
