import dataclasses
import fractions
import random

import pytest

from helpers import key_of, load

m = load(key_of(__file__))
R = m.Ratio


def test_normalisation_and_text():
    assert repr(R(2, -4)) == "Ratio(-1, 2)" and str(R(6, 3)) == "2" and str(R(3, 9)) == "1/3"
    with pytest.raises(ZeroDivisionError):
        R(1, 0)


def test_arithmetic_against_fractions():
    rng = random.Random(0)
    for _ in range(300):
        a, b = rng.randint(-20, 20), rng.randint(1, 20)
        c, d = rng.randint(-20, 20), rng.randint(1, 20)
        x, y = R(a, b), R(c, d)
        fx, fy = fractions.Fraction(a, b), fractions.Fraction(c, d)
        for got, want in [(x + y, fx + fy), (x - y, fx - fy), (x * y, fx * fy)]:
            assert (got.num, got.den) == (want.numerator, want.denominator)
        assert (x < y) == (fx < fy) and (x >= y) == (fx >= fy)


def test_ints_and_reflected_ops():
    assert 1 + R(1, 2) == R(3, 2) and R(1, 2) + 1 == R(3, 2) and 1 - R(1, 4) == R(3, 4) and 3 * R(1, 3) == 1
    assert R(4, 2) == 2 and hash(R(4, 2)) == hash(2) and {R(1, 2), R(2, 4)} == {R(1, 2)}
    assert sum([R(1, 3)] * 3) == 1
    with pytest.raises(TypeError):
        R(1, 2) + "a"
    with pytest.raises(TypeError):
        R(1, 2) * 0.5
    assert float(R(1, 4)) == 0.25 and not R(0, 5) and R(1, 5)
    assert sorted([R(1, 2), R(-1, 3), R(1, 3)]) == [R(-1, 3), R(1, 3), R(1, 2)]


def test_split_enum():
    assert m.Split.TRAIN == "train" and m.Split("valid") is m.Split.VALID
    assert [s.value for s in m.Split] == ["train", "valid", "test"]
    with pytest.raises(ValueError):
        m.Split("dev")


def test_run_config():
    c = m.RunConfig(lr=1e-3)
    assert dataclasses.is_dataclass(c) and c.split is m.Split.TRAIN and c.tags == []
    assert m.RunConfig().tags is not m.RunConfig().tags
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.lr = 0.5
    d = c.with_batch(128)
    assert d.batch_size == 128 and c.batch_size == 32 and d.lr == c.lr
    with pytest.raises(ValueError):
        m.RunConfig(lr=0)
    with pytest.raises(ValueError):
        m.RunConfig(batch_size=0)
