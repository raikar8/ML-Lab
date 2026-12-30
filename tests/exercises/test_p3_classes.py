import ast
import random
from pathlib import Path

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_audio_clip():
    src = [0.1, -0.5, 0.25, 0.0]
    c = m.AudioClip("intro", src, 16000)
    src.append(9.0)
    assert len(c.samples) == 4, "store a copy of samples"
    assert c.duration() == 4 / 16000 and c.peak() == 0.5
    assert c.apply_gain(2.0) is None and c.samples == [0.2, -1.0, 0.5, 0.0]
    assert repr(c) == "AudioClip(name='intro', n=4, rate=16000)"
    assert m.AudioClip("e", [], 8000).peak() == 0.0
    with pytest.raises(ValueError):
        m.AudioClip("x", [], 0)


def test_silence_is_a_classmethod():
    s = m.AudioClip.silence(0.5, rate=8000)
    assert isinstance(s, m.AudioClip) and s.name == "silence" and s.samples == [0.0] * 4000

    class Stereo(m.AudioClip):
        pass

    assert type(Stereo.silence(0.1)) is Stereo, "use cls(...) so subclasses get their own type"


def test_ring_buffer_behaviour():
    rb = m.RingBuffer(3)
    assert len(rb) == 0 and rb.to_list() == [] and not rb.is_full() and rb.capacity == 3
    for i in range(5):
        rb.push(i)
    assert rb.to_list() == [2, 3, 4] and len(rb) == 3 and rb.is_full()
    with pytest.raises(AttributeError):
        rb.capacity = 10
    with pytest.raises(ValueError):
        m.RingBuffer(0)


def test_ring_buffer_matches_reference_and_no_deque():
    rng = random.Random(0)
    for _ in range(50):
        cap = rng.randint(1, 6)
        rb, ref = m.RingBuffer(cap), []
        for _ in range(rng.randint(0, 20)):
            x = rng.random()
            rb.push(x)
            ref = (ref + [x])[-cap:]
            assert rb.to_list() == ref and len(rb) == len(ref)
    module = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    tree = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "RingBuffer")
    assert not any(isinstance(n, (ast.Name, ast.Attribute)) and getattr(n, "id", getattr(n, "attr", "")) == "deque"
                   for n in ast.walk(tree))
