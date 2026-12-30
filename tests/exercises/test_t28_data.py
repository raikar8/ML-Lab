import torch

from helpers import key_of, load

m = load(key_of(__file__))


def test_tokenizer_roundtrip():
    tok = m.ByteTokenizer()
    for s in ["hello", "naïve café — 東京 🎧", "", "a\nb\tc"]:
        ids = tok.encode(s)
        assert ids.dtype == torch.long and tok.decode(ids) == s and (len(ids) == 0 or int(ids.max()) < tok.vocab_size)
    assert len(tok.encode("é")) == 2                      # UTF-8 bytes, not characters
    assert isinstance(tok.decode([0xFF, 0x41]), str)      # invalid bytes don't raise


def test_split_is_contiguous():
    t = torch.arange(100)
    tr, va = m.split(t, 0.1)
    assert torch.equal(tr, torch.arange(90)) and torch.equal(va, torch.arange(90, 100))
    tr, va = m.split(t, 0.25)
    assert len(tr) == 75 and len(va) == 25


def test_batches_shift_and_bounds():
    data = torch.arange(1000)
    g = torch.Generator().manual_seed(0)
    x, y = m.get_batch(data, 8, 16, g)
    assert x.shape == y.shape == (8, 16) and x.dtype == torch.long
    assert torch.equal(y, x + 1)                          # with data = arange, targets are inputs + 1
    small = torch.arange(18)
    for s in range(50):
        x, y = m.get_batch(small, 4, 16, torch.Generator().manual_seed(s))
        assert int(y.max()) <= 17                         # never reads past the end
    a = m.get_batch(data, 4, 8, torch.Generator().manual_seed(3))
    b = m.get_batch(data, 4, 8, torch.Generator().manual_seed(3))
    assert torch.equal(a[0], b[0])
    starts = {int(m.get_batch(data, 1, 8, torch.Generator().manual_seed(s))[0][0, 0]) for s in range(30)}
    assert len(starts) > 20                               # random positions, not always the start
