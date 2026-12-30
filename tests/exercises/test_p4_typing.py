import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_generic_syntax_used():
    assert len(m.first.__type_params__) == 1, "write def first[T](...)"
    assert len(m.Stack.__type_params__) == 1, "write class Stack[T]:"


def test_first():
    assert m.first([3, 4]) == 3 and m.first([], default=0) == 0 and m.first("") is None


def test_stack():
    s = m.Stack()
    assert not s and len(s) == 0 and s.peek() is None
    s.push(1); s.push(2)
    assert s and s.peek() == 2 and s.pop() == 2 and s.pop() == 1
    with pytest.raises(IndexError, match="empty stack"):
        s.pop()


def test_protocol_and_narrowing():
    class Clip:
        def __init__(self, d):
            self.d = d

        def duration(self):
            return self.d

    assert m.total_duration([Clip(1.5), Clip(2.0)]) == 3.5 and m.total_duration([]) == 0
    assert m.parse_maybe_int(None) is None and m.parse_maybe_int("12") == 12 and m.parse_maybe_int("x") is None
