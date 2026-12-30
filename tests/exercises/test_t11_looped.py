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

from tiny_tf.analysis import param_count
from tiny_tf.model import LoopedLM as Ref


def test_exit_distribution():
    lam = [torch.tensor([0.5, 1.0]), torch.tensor([0.5, 0.3]), torch.tensor([0.9, 0.9])]
    p = m.exit_distribution(lam)
    assert torch.allclose(p[:, 0], torch.tensor([0.5, 0.25, 0.25])) and torch.allclose(p.sum(0), torch.ones(2))
    assert torch.allclose(p[:, 1], torch.tensor([1.0, 0.0, 0.0]))


def test_matches_reference_and_reductions():
    cfg = ModelConfig(n_loops=3)
    ref = Ref(cfg).eval()
    mine = m.LoopedLM(cfg).eval()
    mine.load_state_dict(ref.state_dict())
    idx = torch.randint(0, 256, (2, 7))
    assert torch.allclose(mine(idx), ref(idx), atol=1e-5)
    logits, p = mine(idx, return_exit=True)
    assert p.shape == (3, 2, 7) and torch.allclose(p.sum(0), torch.ones(2, 7), atol=1e-6)
    assert param_count(mine) == param_count(m.LoopedLM(cfg.with_(n_loops=8)))


def test_one_loop_no_injection_is_a_plain_stack_and_cache_works():
    cfg = ModelConfig(n_loops=1, inject_input=False)
    lm = m.LoopedLM(cfg).eval()
    plain = DecoderLM(cfg.with_(n_layers=3)).eval()
    sd = {f"blocks.{i}.{k}": v for i, part in enumerate(("prelude", "core", "coda"))
          for k, v in getattr(lm, part)[0].state_dict().items()}
    sd.update({k: v for k, v in lm.state_dict().items() if k.split(".")[0] in ("embed", "norm", "head")})
    plain.load_state_dict(sd)
    idx = torch.randint(0, 256, (1, 8))
    assert torch.allclose(lm(idx), plain(idx), atol=1e-5)
    deep = m.LoopedLM(ModelConfig(n_loops=3)).eval()
    c = deep.new_cache()
    assert len(c) == 1 + 3 * 2
    inc = torch.cat([deep(idx[:, :5], c), deep(idx[:, 5:], c)], 1)
    assert torch.allclose(inc, deep(idx), atol=1e-5)
