import numpy as np
import pytest

from helpers import key_of, load

m = load(key_of(__file__))

import itertools
import math
import random

import torch


def test_sequence_logprob_masks_prompt():
    logits = torch.log(torch.tensor([[[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]]]))
    tokens = torch.tensor([[0, 0, 1]])
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    assert torch.allclose(m.sequence_logprob(logits, tokens, mask), torch.log(torch.tensor([0.9 * 0.8])))


def test_bt_and_dpo():
    assert torch.isclose(m.bt_loss(torch.tensor([0.0]), torch.tensor([0.0])), torch.tensor(math.log(2)))
    pi_c, pi_r = torch.tensor([-5.0]), torch.tensor([-9.0])
    assert torch.isclose(m.dpo_loss(pi_c, pi_r, pi_c, pi_r, 0.1), torch.tensor(math.log(2)))   # policy = reference
    better = m.dpo_loss(torch.tensor([-4.0]), torch.tensor([-10.0]), pi_c, pi_r, 0.1)
    assert better < math.log(2)


def test_group_advantages():
    r = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    a = m.grpo_advantages(r, 4)
    assert torch.allclose(a[:4], torch.tensor([3.0, -1.0, -1.0, -1.0]) / math.sqrt(3), atol=1e-4)
    assert torch.allclose(a[4:], torch.zeros(4))                       # all correct: no signal
    assert torch.allclose(m.grpo_advantages(r, 4, scale=False)[:4], torch.tensor([0.75, -0.25, -0.25, -0.25]))
    assert torch.allclose(m.rloo_advantages(r, 4)[:4], torch.tensor([1.0, -1 / 3, -1 / 3, -1 / 3]))


def test_pass_at_k_unbiased():
    assert m.pass_at_k(10, 0, 3) == 0.0 and m.pass_at_k(10, 10, 1) == 1.0 and m.pass_at_k(5, 3, 3) == 1.0
    n, c, k = 8, 3, 2
    combos = list(itertools.combinations([1] * c + [0] * (n - c), k))
    assert math.isclose(m.pass_at_k(n, c, k), sum(any(x) for x in combos) / len(combos))
