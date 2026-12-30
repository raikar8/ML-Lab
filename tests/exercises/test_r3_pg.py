import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

import torch


def test_returns_to_go_resets_at_episode_end():
    r = torch.tensor([1.0, 1.0, 1.0, 1.0])
    d = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert torch.allclose(m.returns_to_go(r, d, 0.5), torch.tensor([1.5, 1.0, 1.5, 1.0]))


def test_gae_limits():
    torch.manual_seed(0)
    r, v = torch.randn(6), torch.randn(6)
    d = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    last = torch.tensor(0.3)
    nxt = torch.cat([v[1:], last[None]])
    delta = r + 0.9 * (1 - d) * nxt - v
    assert torch.allclose(m.gae(r, v, d, last, 0.9, 0.0), delta, atol=1e-6)
    G = torch.zeros(6); acc = last
    for t in range(5, -1, -1):
        acc = r[t] + 0.9 * (1 - d[t]) * acc
        G[t] = acc
    assert torch.allclose(m.gae(r, v, d, last, 0.9, 1.0), G - v, atol=1e-5)


def test_reinforce_baseline_detached():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    base = torch.tensor([0.5, 0.5], requires_grad=True)
    loss = m.reinforce_loss(logp, torch.tensor([1.0, 2.0]), base)
    loss.backward()
    assert torch.allclose(logp.grad, -torch.tensor([0.5, 1.5]) / 2) and base.grad is None


def test_ppo_clip_behaviour():
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5])).requires_grad_()
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss, frac = m.ppo_clip_loss(new, old, adv, 0.2)
    loss.backward()
    g = new.grad
    assert g[0] == 0 and g[3] == 0                     # clipped: A>0 with r>1+ε, A<0 with r<1−ε
    assert g[1] != 0 and g[2] != 0                     # unclipped side still pushes back
    assert frac == 1.0
    l1, f1 = m.ppo_clip_loss(torch.zeros(3), torch.zeros(3), torch.tensor([1.0, 2.0, 3.0]))
    assert torch.isclose(l1, torch.tensor(-2.0)) and f1 == 0.0
