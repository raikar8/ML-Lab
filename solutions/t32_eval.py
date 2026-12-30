"""
title: Train S05 · Evaluating an LM: fixed-window validation loss, perplexity and bits per byte
week: 0
day: 5
level: easy
time: 20
tags: build-llm, training, evaluation, perplexity
core: yes

Implement:

* `evaluate(model, data, batch, seq, n_batches=8, seed=1234)` → mean of `model.loss(x, y)` over `n_batches` batches
  of random windows drawn from a **fresh** `torch.Generator().manual_seed(seed)` (so every call uses the same windows
  and results are comparable across steps). Use `torch.no_grad()`, put the model in `eval()` mode, and restore the
  mode it had before. Starts: `torch.randint(0, len(data) - seq, (batch,), generator=g)`.
* `perplexity(loss_nats)` → e^loss.
* `bits_per_byte(loss_nats_per_token, bytes_per_token=1.0)` → loss / ln 2 / bytes_per_token.
* `overfitting(train_losses, val_losses, patience=3)` → the index of the evaluation after which the validation loss
  rose for `patience` evaluations in a row while the training loss kept falling, or `None` if that never happens.
"""
import math

import torch


def evaluate(model, data, batch, seq, n_batches=8, seed=1234) -> float:
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            starts = torch.randint(0, len(data) - seq, (batch,), generator=g).tolist()
            x = torch.stack([data[s:s + seq] for s in starts])
            y = torch.stack([data[s + 1:s + seq + 1] for s in starts])
            total += model.loss(x, y).item()
    model.train(was_training)
    return total / n_batches


def perplexity(loss_nats: float) -> float:
    return math.exp(loss_nats)


def bits_per_byte(loss_nats_per_token: float, bytes_per_token: float = 1.0) -> float:
    return loss_nats_per_token / math.log(2) / bytes_per_token


def overfitting(train_losses, val_losses, patience=3):
    run = 0
    for i in range(1, len(val_losses)):
        if val_losses[i] > val_losses[i - 1] and train_losses[i] < train_losses[i - 1]:
            run += 1
            if run == patience:
                return i - patience
        else:
            run = 0
    return None
