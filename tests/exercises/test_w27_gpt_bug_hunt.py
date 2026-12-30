import inspect

import torch
import torch.nn.functional as F

from helpers import key_of, load

m = load(key_of(__file__))


def model(seed=0, **kw):
    torch.manual_seed(seed)
    return m.TinyGPT(**kw).eval()


def test_shapes():
    net = model()
    logits, caches = net(torch.randint(0, 32, (2, 7)))
    assert logits.shape == (2, 7, 32) and len(caches) == 2
    assert caches[0][0].shape == (2, 4, 7, 16)                     # (B, heads, T, head_dim)


def test_attention_matches_sdpa():
    torch.manual_seed(1)
    att = m.Attention(64, 4).eval()
    x = torch.randn(2, 9, 64)
    got, _ = att(x)
    q, k, v = att.qkv(x).split(64, dim=-1)
    q, k, v = (t.view(2, 9, 4, 16).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 9, 64)
    assert torch.allclose(got, att.out(ref), atol=1e-5)


def test_causal():
    net = model(2)
    a = torch.randint(0, 32, (1, 10))
    b = a.clone(); b[0, 6] = (b[0, 6] + 1) % 32
    la, lb = net(a)[0], net(b)[0]
    assert torch.allclose(la[:, :6], lb[:, :6], atol=1e-5) and not torch.allclose(la[:, 6], lb[:, 6])


def test_learns_a_pattern():
    torch.manual_seed(3)
    net = m.TinyGPT()
    seq = torch.tensor([[1, 5, 9, 2, 7] * 8])
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = m.lm_loss(net, seq)
        first = first or loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1 < first
    src = inspect.getsource(m.lm_loss)
    assert ":-1" in src and "1:" in src                             # the shift is explicit


def test_cache_matches_full_forward():
    net = model(4)
    idx = torch.randint(0, 32, (2, 12))
    full, _ = net(idx)
    with torch.no_grad():
        logits, caches = net(idx[:, :5])
        steps = [logits]
        for t in range(5, 12):
            logits, caches = net(idx[:, t:t + 1], caches)
            steps.append(logits)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-4)
    with torch.no_grad():
        l1, c1 = net(idx[:, :8])
        l2, _ = net(idx[:, 8:], c1)                                 # several new tokens at once
    assert torch.allclose(l2, full[:, 8:], atol=1e-4)


def test_generate_cached_equals_uncached():
    net = model(5)
    prompt = torch.randint(0, 32, (3, 4))
    a = m.generate(net, prompt, 20, use_cache=True)
    b = m.generate(net, prompt, 20, use_cache=False)
    assert a.shape == (3, 24) and torch.equal(a, b) and torch.equal(a[:, :4], prompt)
