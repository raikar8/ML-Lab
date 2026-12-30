import random

import pytest
import torch
import torch.nn.functional as F

from helpers import key_of, load

m = load(key_of(__file__))


def examples(seed=0, n=12):
    rng = random.Random(seed)
    return [([rng.randint(1, 49) for _ in range(rng.randint(1, 6))], [rng.randint(1, 49) for _ in range(rng.randint(1, 6))])
            for _ in range(n)]


def test_pack_first_fit_decreasing():
    ex = [([1] * 3, [2] * 3), ([1] * 2, [2] * 2), ([1], [2] * 4), ([1] * 2, [2]), ([1], [2])]   # lengths 6,4,5,3,2
    assert m.pack(ex, 8) == [[0, 4], [2, 3], [1]]               # 6+2, 5+3, 4
    with pytest.raises(ValueError):
        m.pack([([1] * 5, [2] * 5)], 8)
    ex = examples(1, 40)
    bins = m.pack(ex, 16)
    assert sorted(sum(bins, [])) == list(range(40))
    assert all(sum(len(ex[i][0]) + len(ex[i][1]) for i in b) <= 16 for b in bins)
    assert m.padding_waste(ex, bins, 16) < 0.25


def test_row_fields():
    ex = [([5, 6], [7, 8, 9]), ([3], [4])]
    r = m.build_row(ex, [0, 1], 9, pad_id=0)
    assert r["input_ids"].tolist() == [5, 6, 7, 8, 9, 3, 4, 0, 0]
    assert r["labels"].tolist() == [-100, -100, 7, 8, 9, -100, 4, -100, -100]
    assert r["position_ids"].tolist() == [0, 1, 2, 3, 4, 0, 1, 0, 0]
    assert r["seq_id"].tolist() == [0, 0, 0, 0, 0, 1, 1, -1, -1]
    mask = m.attention_mask(r["seq_id"])
    assert mask[6, 5] and mask[6, 6] and not mask[6, 4] and not mask[2, 3] and not mask[7].any() and not mask[:, 8].any()


class TinyCausal(torch.nn.Module):
    """One attention layer with learned positions; accepts an explicit boolean mask."""

    def __init__(self, vocab=50, d=16, max_len=64):
        super().__init__()
        self.tok, self.pos = torch.nn.Embedding(vocab, d), torch.nn.Embedding(max_len, d)
        self.qkv, self.head = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, vocab)

    def forward(self, ids, pos, mask):
        x = self.tok(ids) + self.pos(pos)
        q, k, v = self.qkv(x).chunk(3, -1)
        att = (q @ k.T) / 4.0
        att = att.masked_fill(~mask, float("-inf")).softmax(-1).nan_to_num(0.0)
        return self.head(x + att @ v)


def test_packed_equals_separate():
    torch.manual_seed(0)
    net = TinyCausal().eval()
    ex = examples(3, 10)
    for b in m.pack(ex, 20):
        r = m.build_row(ex, b, 20, pad_id=0)
        logits = net(r["input_ids"], r["position_ids"], m.attention_mask(r["seq_id"]))
        start = 0
        for i in b:
            ids = torch.tensor(ex[i][0] + ex[i][1])
            n = len(ids)
            alone = net(ids, torch.arange(n), torch.ones(n, n, dtype=torch.bool).tril())
            assert torch.allclose(logits[start:start + n], alone, atol=1e-5)
            start += n
        lab = r["labels"]
        loss = F.cross_entropy(logits, lab, ignore_index=-100)
        assert torch.isfinite(loss) and (lab != -100).sum() == sum(len(ex[i][1]) for i in b)
