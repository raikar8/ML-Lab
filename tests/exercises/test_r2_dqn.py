import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

import ast
from pathlib import Path

import torch
import torch.nn.functional as F


def test_replay_buffer_circular_and_sampling():
    buf = m.ReplayBuffer(5, 2)
    for i in range(8):
        buf.push([i, i], i % 2, float(i), [i + 1, i + 1], i == 7)
    assert len(buf) == 5 and sorted(buf.rewards.tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]
    b = buf.sample(5)
    assert set(b) == {"obs", "actions", "rewards", "next_obs", "dones"}
    assert sorted(b["rewards"].tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]       # without replacement


def test_targets():
    nq_t = torch.tensor([[1.0, 3.0], [2.0, 0.5]])
    nq_o = torch.tensor([[5.0, 0.0], [0.0, 1.0]])
    r, d = torch.tensor([1.0, 1.0]), torch.tensor([0.0, 1.0])
    assert torch.allclose(m.dqn_targets(nq_t, r, d, 0.9), torch.tensor([1 + 0.9 * 3.0, 1.0]))
    assert torch.allclose(m.double_dqn_targets(nq_o, nq_t, r, d, 0.9), torch.tensor([1 + 0.9 * 1.0, 1.0]))


def test_huber_and_loss():
    x = torch.linspace(-3, 3, 13)
    assert torch.allclose(m.huber(x), F.huber_loss(x, torch.zeros_like(x), reduction="none"))
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "huber_loss" for n in ast.walk(tree))
    torch.manual_seed(0)
    net, tgt = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    batch = {"obs": torch.randn(4, 3), "actions": torch.tensor([0, 1, 1, 0]), "rewards": torch.ones(4),
             "next_obs": torch.randn(4, 3), "dones": torch.tensor([0.0, 0.0, 1.0, 0.0])}
    loss = m.dqn_loss(net, tgt, batch, 0.99, double=True)
    loss.backward()
    assert net.weight.grad is not None and tgt.weight.grad is None
