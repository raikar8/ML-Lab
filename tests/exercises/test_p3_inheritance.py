import ast
import inspect

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_abstract_base():
    with pytest.raises(TypeError):
        m.Layer("x")

    class Incomplete(m.Layer):
        pass

    with pytest.raises(TypeError):
        Incomplete("y")


def test_layers_and_call_counting():
    s, r, b = m.Scale(2.0), m.ReLU(), m.Bias(1.0)
    assert s([1.0, -2.0]) == [2.0, -4.0] and r([-1.0, 3.0]) == [0.0, 3.0] and b([0.0]) == [1.0]
    assert s.calls == 1 and repr(s) == "Scale(scale2.0)" and repr(r) == "ReLU(relu)"
    for layer in (s, r, b):
        assert isinstance(layer, m.Layer)


def test_sequential_is_a_layer_and_has_layers():
    net = m.Sequential(m.Scale(2.0), m.ReLU(), m.Bias(-1.0))
    assert isinstance(net, m.Layer) and len(net) == 3 and isinstance(net[1], m.ReLU)
    assert net([1.0, -1.0]) == [1.0, -1.0] and net.calls == 1
    net([0.0])
    assert net.count_calls() == {"scale2.0": 2, "relu": 2, "bias": 2}
    nested = m.Sequential(net, m.Scale(10.0))
    assert nested([1.0]) == [10.0]


def test_run_all_is_polymorphic():
    assert m.run_all([m.Scale(3.0), m.Bias(1.0)], [1.0, 2.0]) == [4.0, 7.0]
    tree = ast.parse(inspect.getsource(m.run_all))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"isinstance", "type"}, "rely on polymorphism, not type checks"


def test_protocol_without_inheritance():
    class Doubler:
        def forward(self, x):
            return [2 * v for v in x]

    assert isinstance(Doubler(), m.SupportsForward) and isinstance(m.ReLU(), m.SupportsForward)
    assert not isinstance(object(), m.SupportsForward)


def test_subclasses_call_super():
    for cls in (m.Scale, m.ReLU, m.Bias, m.Sequential):
        src = inspect.getsource(cls.__init__)
        assert "super().__init__" in src, cls
