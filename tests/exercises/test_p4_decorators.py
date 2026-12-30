import pytest

from helpers import key_of, load

m = load(key_of(__file__))


class FakeClock:
    def __init__(self, step=1.0):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def test_count_calls():
    @m.count_calls
    def add(a, b=1):
        """adds"""
        return a + b

    assert add(2) == 3 and add(2, b=5) == 7 and add.calls == 2
    assert add.__name__ == "add" and add.__doc__ == "adds"


def test_timed_with_injected_clock():
    @m.timed(FakeClock(step=0.5))
    def work(x):
        if x < 0:
            raise ValueError
        return x * 2

    assert work(3) == 6 and work.durations == [0.5]
    with pytest.raises(ValueError):
        work(-1)
    assert work.durations == [0.5, 0.5] and work.__name__ == "work"


def test_retry():
    calls = []

    @m.retry(3, (TimeoutError,))
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "ok"

    assert flaky() == "ok" and len(calls) == 3

    @m.retry(2, (TimeoutError,))
    def never():
        raise TimeoutError("x")

    with pytest.raises(TimeoutError):
        never()


def test_registry_returns_original():
    r = m.Registry()

    def relu(x):
        return max(0, x)

    assert r.register("relu")(relu) is relu and r.get("relu") is relu
    with pytest.raises(KeyError):
        r.get("gelu")


def test_temporarily_restores_even_on_error():
    class Cfg:
        lr = 0.1

    c = Cfg()
    c.mode = "train"
    with m.temporarily(c, mode="eval", dropout=0.0) as obj:
        assert obj is c and c.mode == "eval" and c.dropout == 0.0
    assert c.mode == "train" and not hasattr(c, "dropout")
    with pytest.raises(RuntimeError):
        with m.temporarily(c, mode="eval"):
            raise RuntimeError
    assert c.mode == "train"


def test_stopwatch():
    with m.Stopwatch(FakeClock(2.0)) as sw:
        pass
    assert sw.elapsed == 2.0
    sw2 = m.Stopwatch(FakeClock(1.0))
    with pytest.raises(KeyError):
        with sw2:
            raise KeyError
    assert sw2.elapsed == 1.0
