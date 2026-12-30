"""
title: Resumable iterator → sharded, shuffled, batched data loader with exact checkpoint/resume
pattern: Practical build (multi-level)
level: medium
time: 50
frequency: very high
week: 9
day: 3
tags: design, multi-level, iterator-protocol, checkpointing, data-loading, ml-infra
complexity: next O(1) amortised; get_state O(1); set_state O(1) (plus O(n) to rebuild one epoch's permutation)
hint: The state is just the few integers that say where you are: (shard, offset) — or (epoch, position) once you shuffle. Never store the data.
hint: For shuffling, regenerate the epoch's permutation from (seed, epoch) — random.Random(seed * 1_000_003 + epoch) — instead of saving it.
hint: Build each level on the previous one: the batched loader just calls next() on a shuffled iterator and saves *its* state.
follow-up: With 8 data-parallel workers, how do you split the stream so each sample is seen once per epoch and resume still works? (rank-strided indices; state per rank)
follow-up: The dataset is 10 TB of shards on object storage. What changes? (shuffle shard order + a bounded shuffle buffer; state = shard index, offset, buffer RNG state)
follow-up: Why does resumability matter for LLM pre-training? (a crash at step 400k must not repeat or skip data, or the loss curve and the data mix change)

Reported in 2025–26 at OpenAI and Microsoft AI as "resumable iterator with get/set state" and "resumable dataloader".
Training jobs crash; on restart they must continue with **exactly** the next sample.

**Level 1.** `ResumableIterator(items)` — a normal Python iterator over a list (`__iter__`, `__next__` raising
`StopIteration`), plus `get_state()` → a small JSON-serialisable dict and `set_state(state)`. After
`set_state(s)`, iteration continues exactly where it was when `s` was taken.

**Level 2.** `ShardedIterator(shards)` — iterate over a list of lists, shard after shard, skipping empty shards. Same
state methods; the state must not contain any items.

**Level 3.** `ShuffledIterator(items, seed, epochs)` — each epoch visits every item once in a random order that depends
only on `(seed, epoch)`; different epochs use different orders; stops after `epochs` epochs. Resume must reproduce the
same order (store no permutation in the state).

**Level 4.** `BatchLoader(items, batch_size, seed, epochs, drop_last=False)` — yields lists of up to `batch_size`
items from the level-3 order, never mixing two epochs in one batch; the last short batch of an epoch is dropped if
`drop_last`. `get_state()` taken between batches resumes at the next batch.
"""
import random


class ResumableIterator:
    def __init__(self, items):
        self.items = items
        self.pos = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos >= len(self.items):
            raise StopIteration
        x = self.items[self.pos]
        self.pos += 1
        return x

    def get_state(self) -> dict:
        return {"pos": self.pos}

    def set_state(self, state: dict) -> None:
        self.pos = state["pos"]


class ShardedIterator:
    def __init__(self, shards):
        self.shards = shards
        self.shard, self.offset = 0, 0

    def __iter__(self):
        return self

    def __next__(self):
        while self.shard < len(self.shards) and self.offset >= len(self.shards[self.shard]):
            self.shard, self.offset = self.shard + 1, 0
        if self.shard >= len(self.shards):
            raise StopIteration
        x = self.shards[self.shard][self.offset]
        self.offset += 1
        return x

    def get_state(self) -> dict:
        return {"shard": self.shard, "offset": self.offset}

    def set_state(self, state: dict) -> None:
        self.shard, self.offset = state["shard"], state["offset"]


class ShuffledIterator:
    def __init__(self, items, seed, epochs):
        self.items, self.seed, self.epochs = items, seed, epochs
        self.epoch, self.pos = 0, 0
        self.order = self.permutation(0)

    def permutation(self, epoch) -> list:
        """Deterministic order of indices for one epoch."""
        idx = list(range(len(self.items)))
        random.Random(self.seed * 1_000_003 + epoch).shuffle(idx)
        return idx

    def __iter__(self):
        return self

    def __next__(self):
        if self.epoch < self.epochs and self.pos >= len(self.items):
            self.epoch, self.pos = self.epoch + 1, 0
            self.order = self.permutation(self.epoch)
        if self.epoch >= self.epochs or not self.items:
            raise StopIteration
        x = self.items[self.order[self.pos]]
        self.pos += 1
        return x

    def get_state(self) -> dict:
        return {"epoch": self.epoch, "pos": self.pos}

    def set_state(self, state: dict) -> None:
        self.epoch, self.pos = state["epoch"], state["pos"]
        self.order = self.permutation(self.epoch)


class BatchLoader:
    def __init__(self, items, batch_size, seed, epochs, drop_last=False):
        self.n, self.batch_size, self.drop_last = len(items), batch_size, drop_last
        self.source = ShuffledIterator(items, seed, epochs)

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            st = self.source.get_state()
            if st["pos"] >= self.n:                        # start a new epoch at a batch boundary
                st = {"epoch": st["epoch"] + 1, "pos": 0}
                if st["epoch"] >= self.source.epochs:
                    raise StopIteration
                self.source.set_state(st)
            take = min(self.batch_size, self.n - st["pos"])
            if take <= 0:
                raise StopIteration
            batch = [next(self.source) for _ in range(take)]
            if take < self.batch_size and self.drop_last:
                continue
            return batch

    def get_state(self) -> dict:
        return self.source.get_state()

    def set_state(self, state: dict) -> None:
        self.source.set_state(state)
