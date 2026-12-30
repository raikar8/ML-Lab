import ast
import inspect
import random

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def ref_delay(x, d, mix):
    return [x[n] + mix * (x[n - d] if n >= d else 0.0) for n in range(len(x))]


def test_delay_streaming_equals_whole():
    rng = random.Random(0)
    x = [rng.uniform(-1, 1) for _ in range(300)]
    whole = m.Delay(7, 0.5).process(x)
    assert whole == pytest.approx(ref_delay(x, 7, 0.5))
    d = m.Delay(7, 0.5)
    chunks, i = [], 0
    while i < len(x):
        n = rng.randint(1, 20)
        chunks += d.process(x[i:i + n])
        i += n
    assert chunks == pytest.approx(whole)
    d.reset()
    assert d.process(x[:10]) == pytest.approx(whole[:10])
    with pytest.raises(ValueError):
        m.Delay(0, 0.5)


def test_chain_is_an_effect_and_then_is_immutable():
    c = m.Chain([m.Gain(20)])
    c2 = c.then(m.Delay(1, 1.0))
    assert isinstance(c2, m.Effect) and len(c) == 1 and len(c2) == 2
    assert c2.process([0.1, 0.0]) == pytest.approx([1.0, 1.0])
    c2.reset()
    assert c2.process([0.0, 0.0]) == pytest.approx([0.0, 0.0])
    nested = m.Chain([c, m.Gain(-20)])
    assert nested.process([0.5]) == pytest.approx([0.5])
    with pytest.raises(TypeError):
        m.Effect()


def test_factory():
    e = m.build({"kind": "delay", "delay": 2, "mix": 0.5})
    assert isinstance(e, m.Delay) and e.delay == 2
    assert isinstance(m.build({"kind": "gain", "db": 6}), m.Gain)
    with pytest.raises(KeyError, match="delay"):
        m.build({"kind": "reverb"})
    tree = ast.parse(inspect.getsource(m.build))
    assert not any(isinstance(n, ast.If) for n in ast.walk(tree)), "look the class up in REGISTRY"
