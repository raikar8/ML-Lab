"""
title: Train S01 · Byte tokens, a contiguous train/validation split and random-window batches
week: 0
day: 1
level: easy
time: 20
tags: build-llm, training, data, batching, tokenization
core: yes

Implement the data side of LM training (no tokenizer download needed):

* `ByteTokenizer` with `vocab_size = 256`, `encode(text) -> LongTensor` (the UTF-8 bytes) and `decode(ids) -> str`
  (invalid byte sequences replaced, never an exception). `decode(encode(s)) == s` for any string.
* `split(tokens, val_frac=0.1)` → `(train, val)`: the first `1 − val_frac` of the tokens and the rest, **contiguous**
  (no shuffling), so validation text is never seen in training.
* `get_batch(data, batch, seq, generator=None)` → `(x, y)`, both `(batch, seq)` LongTensors: `batch` windows starting at
  random positions drawn with `torch.randint(..., generator=generator)`; `y` is `x` shifted left by one
  (`y[b, t] == data[start_b + t + 1]`). Every window must lie inside `data`. The same generator seed gives the same batch.
"""
import torch


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)

    def decode(self, ids) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def split(tokens: torch.Tensor, val_frac: float = 0.1):
    n = int(len(tokens) * (1 - val_frac))
    return tokens[:n], tokens[n:]


def get_batch(data: torch.Tensor, batch: int, seq: int, generator=None):
    starts = torch.randint(0, len(data) - seq - 1 + 1, (batch,), generator=generator)
    x = torch.stack([data[s:s + seq] for s in starts.tolist()])
    y = torch.stack([data[s + 1:s + seq + 1] for s in starts.tolist()])
    return x, y
