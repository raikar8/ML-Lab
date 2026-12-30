import ast
import inspect

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_level1_calculator():
    ev = m.evaluate_expression
    assert ev("1 + 2 * 3") == 7 and ev("(1 + 2) * 3") == 9 and ev("10 / 4") == 2.5
    assert ev(" 2 - 3 - 4 ") == -5 and ev("2 * (3 + 4) - -1") == 15 and ev("-(2 + 3) * 2") == -10
    assert ev("1.5 * 2") == 3 and ev("8 / 2 / 2") == 2 and ev("42") == 42
    for bad in ["1 +", "(1 + 2", "1 2", "* 3"]:
        with pytest.raises(ValueError):
            ev(bad)


def test_no_eval():
    tree = ast.parse(inspect.getsource(m))
    names = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not names & {"eval", "exec", "compile"}


def test_level2_references_and_caching():
    s = m.Sheet()
    s.set("A1", 2)
    s.set("B1", "=A1*10")
    s.set("C1", "=B1+A1+Z9")                      # Z9 empty = 0
    assert s.get("C1") == 22
    n = s.evaluations
    assert s.get("C1") == 22 and s.get("B1") == 20 and s.evaluations == n      # cached
    s.set("A1", 3)
    assert s.get("C1") == 33 and s.evaluations == n + 2                         # both recomputed once
    s.set("D1", 7)
    assert s.get("C1") == 33 and s.evaluations == n + 2                         # unrelated change
    s.set("B1", 5)                                                              # formula replaced by a number
    assert s.get("C1") == 8
    s.set("A1", 100)
    assert s.get("C1") == 105                                                   # B1 no longer depends on A1


def test_level3_cycles():
    s = m.Sheet()
    s.set("A1", "=B1+1")
    s.set("B1", "=C1+1")
    with pytest.raises(ValueError):
        s.set("C1", "=A1")
    with pytest.raises(ValueError):
        s.set("D1", "=D1")
    assert s.get("A1") == 2 and s.get("C1") == 0                               # unchanged
    s.set("C1", 5)
    assert s.get("A1") == 7


def test_level4_sum_ranges():
    s = m.Sheet()
    for i in range(1, 4):
        s.set(f"A{i}", i)
        s.set(f"B{i}", 10 * i)
    s.set("C1", "=SUM(A1:B3) / 2")
    assert s.get("C1") == 33
    s.set("B2", 0)
    assert s.get("C1") == 23
    with pytest.raises(ValueError):
        s.set("A2", "=SUM(C1:C1)")
    s.set("AA10", "=SUM(B3:A1) + 1")                # reversed corners, two-letter column
    assert s.get("AA10") == 47
