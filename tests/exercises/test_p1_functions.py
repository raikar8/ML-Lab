import inspect

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_clip():
    assert m.clip(3) == 1.0 and m.clip(-3, low=-2) == -2 and m.clip(0.5, 0, 1) == 0.5
    with pytest.raises(ValueError):
        m.clip(0, low=2, high=1)


def test_mean():
    assert m.mean(1, 2, 3) == 2.0 and m.mean(5) == 5.0
    with pytest.raises(ValueError):
        m.mean()


def test_append_item_has_no_shared_default():
    assert m.append_item(1) == [1]
    assert m.append_item(2) == [2]                     # a fresh list each call
    mine = [0]
    assert m.append_item(5, mine) is mine and mine == [0, 5]
    assert inspect.signature(m.append_item).parameters["items"].default is None


def test_apply_n():
    assert m.apply_n(lambda v: v * 2, 1, 3) == 8
    assert m.apply_n(str.upper, "a", 0) == "a"


def test_describe():
    assert m.describe("snr", value=12.345, unit="dB") == "snr = 12.35 dB"
    assert m.describe("lr", value=0.1, digits=1, step=3) == "lr = 0.1 (step=3)"
    assert m.describe("x", value=2, digits=0, b=2, a=1) == "x = 2 (a=1) (b=2)"
    with pytest.raises(TypeError):
        m.describe("snr", 12.3)                        # value must be passed by keyword
