import math

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_channel_property_validation():
    ch = m.Channel("vox", 20)
    assert ch.gain_db == 20.0 and isinstance(ch.gain_db, float) and math.isclose(ch.linear_gain, 10.0)
    with pytest.raises(ValueError):
        ch.gain_db = 30
    with pytest.raises(ValueError):
        m.Channel("bad", -100)
    with pytest.raises(AttributeError):
        ch.linear_gain = 2.0
    assert isinstance(m.Channel.__dict__["gain_db"], property)
    assert isinstance(m.Channel.__dict__["db_to_linear"], staticmethod) and math.isclose(m.Channel.db_to_linear(0), 1)


def test_process_and_mute():
    ch = m.Channel("kick", 0)
    x = [0.5, -0.25]
    assert ch.process(x) == x and ch.process(x) is not x
    ch.muted = True
    assert ch.process(x) == [0.0, 0.0]


def test_class_attribute_counts_instances():
    before = m.Channel.created
    m.Channel("a"); m.Channel("b")
    assert m.Channel.created == before + 2
    assert "created" not in m.Channel("c").__dict__


def test_mixer():
    mx = m.Mixer()
    mx.add(m.Channel("vox", 20)); mx.add(m.Channel("bass", 0))
    with pytest.raises(ValueError):
        mx.add(m.Channel("vox"))
    assert mx.channel_names() == ["bass", "vox"]
    out = mx.mix({"vox": [0.01, 0.02], "bass": [0.5, 0.5], "ghost": [9, 9]})
    assert out == pytest.approx([0.6, 0.7])
    with pytest.raises(ValueError):
        mx.mix({"vox": [0.1], "bass": [0.1, 0.2]})
    assert not any(isinstance(v, dict) for k, v in vars(mx).items() if not k.startswith("_"))
