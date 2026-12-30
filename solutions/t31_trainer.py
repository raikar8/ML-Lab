"""
title: Train S04 · A resumable training loop with gradient accumulation and clipping
week: 0
day: 4
level: hard
time: 40
tags: build-llm, training, training-loop, accumulation, checkpointing, pytorch
core: yes

Implement `Trainer(model, data, batch, seq, accum=1, max_lr=3e-3, min_lr=3e-4, warmup=10, total=100, clip=1.0,
weight_decay=0.1, seed=0)` for a model with `model.loss(x, y)` (any `tiny_tf` model):

* It owns an AdamW optimiser (betas (0.9, 0.95), decay only on parameters with `dim() >= 2`), a `torch.Generator`
  seeded with `seed` used for **all** batch sampling, and a step counter starting at 0.
* `sample()` → `(x, y)`: `batch` random windows of length `seq` from `data` (targets shifted by one), drawn with
  `torch.randint(0, len(data) - seq, (batch,), generator=self.gen)`.
* `train_step()` → the step's loss (float, averaged over micro-batches): set every group's lr to the warmup + cosine
  value for the current step, zero the gradients, run `accum` micro-batches each contributing `loss / accum` to the
  gradient, clip the global gradient norm to `clip` (skip when `clip` is `None`), step the optimiser, increment the step.
* `state_dict()` / `load_state_dict(state)` — everything needed for an **exact** resume: model, optimiser, step and
  the generator's state. A run stopped at any step and resumed into a fresh `Trainer` must produce bit-identical
  losses to an uninterrupted run.
"""
import math

import torch


class Trainer:
    def __init__(self, model, data, batch, seq, accum=1, max_lr=3e-3, min_lr=3e-4, warmup=10, total=100, clip=1.0,
                 weight_decay=0.1, seed=0):
        self.model, self.data, self.batch, self.seq, self.accum = model, data, batch, seq, accum
        self.max_lr, self.min_lr, self.warmup, self.total, self.clip = max_lr, min_lr, warmup, total, clip
        seen, decay, no_decay = set(), [], []
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                (decay if p.dim() >= 2 else no_decay).append(p)
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                      {"params": no_decay, "weight_decay": 0.0}], lr=max_lr, betas=(0.9, 0.95))
        self.gen = torch.Generator().manual_seed(seed)
        self.step = 0

    def lr(self) -> float:
        s = self.step
        if s < self.warmup:
            return self.max_lr * (s + 1) / self.warmup
        if s >= self.total:
            return self.min_lr
        progress = (s - self.warmup) / max(1, self.total - self.warmup)
        return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def sample(self):
        starts = torch.randint(0, len(self.data) - self.seq, (self.batch,), generator=self.gen).tolist()
        x = torch.stack([self.data[s:s + self.seq] for s in starts])
        y = torch.stack([self.data[s + 1:s + self.seq + 1] for s in starts])
        return x, y

    def train_step(self) -> float:
        for g in self.opt.param_groups:
            g["lr"] = self.lr()
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(self.accum):
            x, y = self.sample()
            loss = self.model.loss(x, y) / self.accum
            loss.backward()
            total += loss.item()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self.step += 1
        return total

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "step": self.step,
                "gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.step = state["step"]
        self.gen.set_state(state["gen"])
