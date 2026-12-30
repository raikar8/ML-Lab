import copy
import io

import torch

from helpers import key_of, load
from tiny_tf import DecoderLM, ModelConfig

m = load(key_of(__file__))
CFG = ModelConfig(d_model=32, n_layers=1, n_heads=2)
DATA = torch.randint(0, 256, (5000,), generator=torch.Generator().manual_seed(0))


def fresh(seed=0):
    torch.manual_seed(seed)
    return DecoderLM(CFG)


def test_trains_and_schedules():
    tr = m.Trainer(fresh(), torch.tensor(list(b"abcdefgh" * 400)), batch=8, seq=16, warmup=5, total=60, max_lr=1e-2)
    losses = [tr.train_step() for _ in range(60)]
    assert tr.step == 60 and losses[-1] < 0.5 * losses[0]
    assert abs(tr.opt.param_groups[0]["lr"] - tr.lr()) < 0.5 and tr.opt.param_groups[1]["weight_decay"] == 0.0
    t2 = m.Trainer(fresh(), DATA, 2, 8, warmup=4, total=20, max_lr=1.0, min_lr=0.0)
    t2.train_step()
    assert abs(t2.opt.param_groups[0]["lr"] - 0.25) < 1e-12               # warmup lr used at step 0


def test_accumulation_equals_one_big_batch():
    # same seed: one draw of 8 starts equals four draws of 2, so both trainers see the same 8 windows
    a, b = fresh(1), fresh(1)
    b.load_state_dict(a.state_dict())
    ta = m.Trainer(a, DATA, batch=8, seq=16, accum=1, clip=None, seed=7, warmup=1)
    tb = m.Trainer(b, DATA, batch=2, seq=16, accum=4, clip=None, seed=7, warmup=1)
    la, lb = ta.train_step(), tb.train_step()
    assert abs(la - lb) < 1e-5                                               # mean loss over the same tokens
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p, q, atol=1e-6)                               # identical update
    t = m.Trainer(fresh(2), DATA, batch=2, seq=16, accum=4)
    calls = []
    orig = t.sample
    t.sample = lambda: calls.append(1) or orig()
    t.train_step()
    assert len(calls) == 4                                                   # accum micro-batches per step


def test_clipping_applied():
    tr = m.Trainer(fresh(3), DATA, batch=4, seq=8, clip=1e-3, max_lr=0.0, min_lr=0.0, warmup=1)
    tr.train_step()
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in tr.model.parameters() if p.grad is not None)).item()
    assert norm <= 1e-3 * 1.01


def test_exact_resume():
    def run(stop_at=None):
        tr = m.Trainer(fresh(4), DATA, batch=4, seq=16, accum=2, warmup=5, total=30, seed=11)
        losses = []
        for _ in range(30):
            if stop_at is not None and tr.step == stop_at:
                buf = io.BytesIO(); torch.save(tr.state_dict(), buf); buf.seek(0)
                tr = m.Trainer(fresh(99), DATA, batch=4, seq=16, accum=2, warmup=5, total=30, seed=12345)
                tr.load_state_dict(torch.load(buf, weights_only=False))
            losses.append(tr.train_step())
        return losses
    full = run()
    assert run(stop_at=13) == full and run(stop_at=1) == full
    st = m.Trainer(fresh(5), DATA, 2, 8).state_dict()
    assert {"model", "opt", "step", "gen"} <= set(st) and copy.deepcopy(st)["step"] == 0
