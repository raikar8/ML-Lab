import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_parse_sample_rate():
    assert m.parse_sample_rate("16000") == 16000
    assert m.parse_sample_rate(" 16 kHz ") == 16000 and m.parse_sample_rate("44.1khz".replace(".1", "")) == 44000
    assert issubclass(m.ConfigError, ValueError)
    with pytest.raises(m.ConfigError) as e:
        m.parse_sample_rate("fast")
    assert isinstance(e.value.__cause__, ValueError)
    with pytest.raises(m.ConfigError):
        m.parse_sample_rate("-8000")


def test_load_settings_collects_all_problems():
    assert m.load_settings({}) == (16000, 1)
    assert m.load_settings({"sample_rate": "48kHz", "channels": 2}) == (48000, 2)
    with pytest.raises(m.ConfigError) as e:
        m.load_settings({"sample_rate": "x", "channels": 5})
    msg = str(e.value)
    assert "sample rate" in msg and "channels" in msg and "; " in msg
    with pytest.raises(m.ConfigError):
        m.load_settings({"channels": True})


def test_safe_mean():
    assert m.safe_mean(["1", 2, "x", None, 3.0]) == 2.0
    assert m.safe_mean(["a", None]) is None and m.safe_mean([]) is None

    class Weird:
        def __float__(self):
            raise RuntimeError("not a conversion error")

    with pytest.raises(RuntimeError):
        m.safe_mean([1, Weird()])


def test_call_with_retry():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError("slow")
        return "ok"

    assert m.call_with_retry(flaky, 5, (TimeoutError,)) == "ok" and len(calls) == 3
    calls.clear()
    with pytest.raises(TimeoutError):
        m.call_with_retry(flaky, 2, (TimeoutError,))
    assert len(calls) == 2

    def broken():
        calls.append(1)
        raise KeyError("bug")

    calls.clear()
    with pytest.raises(KeyError):
        m.call_with_retry(broken, 5, (TimeoutError,))
    assert len(calls) == 1
