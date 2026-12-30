import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from helpers import key_of, load

m = load(key_of(__file__))
torch.manual_seed(0)


def uses(attr):
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    return any(isinstance(n, ast.Attribute) and n.attr == attr for n in ast.walk(tree))

import math
import struct


def test_twos_complement():
    assert m.twos_complement(-1, 8) == "11111111" and m.twos_complement(5, 4) == "0101"
    assert m.twos_complement(-128, 8) == "10000000"
    for v in range(-8, 8):
        assert m.from_twos_complement(m.twos_complement(v, 4)) == v
    with pytest.raises(ValueError):
        m.twos_complement(128, 8)


def test_q15():
    assert m.to_q15(0.5) == 16384 and m.to_q15(1.0) == 32767 and m.to_q15(-1.0) == -32768
    assert m.from_q15(m.q15_mul(m.to_q15(0.5), m.to_q15(0.25))) == pytest.approx(0.125, abs=1e-4)
    assert m.q15_mul(-32768, -32768) == 32767                         # saturates instead of wrapping


def test_decode_float_matches_hardware():
    for x in (1.0, -2.5, 3.140625, 1e-40, 65504.0):
        bits = format(struct.unpack(">I", struct.pack(">f", x))[0], "032b")
        assert m.decode_float(bits, 8, 23) == pytest.approx(x, rel=1e-6, abs=1e-45)
    assert m.decode_float("0111110000000000", 5, 10) == math.inf      # fp16 +inf
    assert m.decode_float("0111101111111111", 5, 10) == 65504.0       # fp16 max
    assert m.decode_float("0000000000000001", 5, 10) == 2.0 ** -24    # fp16 smallest subnormal


def test_fp4_values():
    assert m.fp4_e2m1_values() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
