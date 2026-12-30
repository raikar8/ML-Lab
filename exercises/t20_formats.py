"""
title: Compression S01 · Number formats from the bits up
week: 0
day: 1
level: easy
time: 35
tags: quantization, number-formats, fixed-point, build-llm
core: yes

* `twos_complement(value, bits)` — the bit string (e.g. "11111111" for −1 in 8 bits); `ValueError` if out of range.
* `from_twos_complement(bitstr)` — the inverse.
* `to_q15(x)` / `from_q15(q)` — Q1.15 fixed point: q = clamp(round(x·2¹⁵), −32768, 32767) and back.
* `q15_mul(a, b)` — multiply two Q15 integers: (a·b + 2¹⁴) >> 15, saturated to int16 range.
* `decode_float(bits, exp_bits, man_bits)` — decode an IEEE-style bit string (sign, exponent with bias 2^(e−1) − 1,
  mantissa) into a Python float, including subnormals (exponent field 0) and returning `inf`/`nan` for an all-ones
  exponent. (FP8 E4M3's special "no infinity" rule is not needed here.)
* `fp4_e2m1_values()` — the 8 non-negative values representable by FP4 E2M1 (exponent bias 1, subnormal at e = 0),
  sorted.
"""

import math

def twos_complement(value: int, bits: int) -> str:
    raise NotImplementedError  # TODO: implement


def from_twos_complement(bitstr: str) -> int:
    raise NotImplementedError  # TODO: implement


def to_q15(x: float) -> int:
    raise NotImplementedError  # TODO: implement


def from_q15(q: int) -> float:
    raise NotImplementedError  # TODO: implement


def q15_mul(a: int, b: int) -> int:
    raise NotImplementedError  # TODO: implement


def decode_float(bits: str, exp_bits: int, man_bits: int) -> float:
    raise NotImplementedError  # TODO: implement


def fp4_e2m1_values() -> list[float]:
    raise NotImplementedError  # TODO: implement
