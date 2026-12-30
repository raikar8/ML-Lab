import ast
import inspect
import random

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_fizzbuzz():
    assert m.fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]
    out = m.fizzbuzz(30)
    assert out[14] == "FizzBuzz" and out[29] == "FizzBuzz" and out[8] == "Fizz" and out[9] == "Buzz"
    assert m.fizzbuzz(0) == []


def test_collatz():
    assert m.collatz_steps(1) == 0 and m.collatz_steps(6) == 8 and m.collatz_steps(27) == 111
    with pytest.raises(ValueError):
        m.collatz_steps(0)


def test_first_index_above():
    assert m.first_index_above([1, 5, 2, 7], 4) == 1
    assert m.first_index_above([1, 2], 9) == -1 and m.first_index_above([], 0) == -1
    rng = random.Random(0)
    for _ in range(200):
        xs = [rng.randint(0, 20) for _ in range(rng.randint(0, 10))]
        t = rng.randint(0, 20)
        want = next((i for i, x in enumerate(xs) if x > t), -1)
        assert m.first_index_above(xs, t) == want
    tree = ast.parse(inspect.getsource(m.first_index_above))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "index" for n in ast.walk(tree)), "write the loop yourself"


def test_count_vowels_and_running_max():
    assert m.count_vowels("Speech Enhancement") == 6 and m.count_vowels("rhythm") == 0
    assert m.running_max([3, 1, 4, 1, 5]) == [3, 3, 4, 4, 5]
    assert m.running_max([]) == [] and m.running_max([-2, -5]) == [-2, -2]
