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

import math


def test_first_token_follows_target_distribution():
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.tensor([1.5, 0.2, -0.3, 0.9, 0.0]), 0)
    q = torch.softmax(torch.tensor([0.0, 1.5, 0.5, -1.0, 0.2]), 0)
    counts = torch.zeros(5)
    for _ in range(20000):
        x = torch.multinomial(q, 1, generator=g).item()
        counts[m.accept_or_resample(p, q, x, g)[0]] += 1
    assert (counts / counts.sum() - p).abs().max() < 0.015


def test_identical_draft_always_accepted():
    g = torch.Generator().manual_seed(1)
    p = torch.softmax(torch.randn(6, generator=g), 0)
    drafts = torch.multinomial(p, 3, replacement=True, generator=g)
    out = m.verify(p.repeat(3, 1), p.repeat(3, 1), drafts, p, g)
    assert out[:3] == drafts.tolist() and len(out) == 4


def test_rejection_stops_early_and_expected_tokens():
    p = torch.tensor([0.0, 1.0]); q = torch.tensor([1.0, 0.0])
    out = m.verify(p.repeat(3, 1), q.repeat(3, 1), torch.tensor([0, 0, 0]), p)
    assert out == [1]                                     # rejected at once, resampled from the residual
    assert math.isclose(m.expected_tokens(0.8, 4), (1 - 0.8 ** 5) / 0.2) and m.expected_tokens(1.0, 3) == 4
