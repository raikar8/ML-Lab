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
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise ValueError("out of range")
    return format(value & ((1 << bits) - 1), f"0{bits}b")


def from_twos_complement(bitstr: str) -> int:
    v = int(bitstr, 2)
    return v - (1 << len(bitstr)) if bitstr[0] == "1" else v


def to_q15(x: float) -> int:
    return max(-32768, min(32767, round(x * 32768)))


def from_q15(q: int) -> float:
    return q / 32768


def q15_mul(a: int, b: int) -> int:
    return max(-32768, min(32767, (a * b + (1 << 14)) >> 15))


def decode_float(bits: str, exp_bits: int, man_bits: int) -> float:
    s = -1.0 if bits[0] == "1" else 1.0
    e = int(bits[1:1 + exp_bits], 2)
    m = int(bits[1 + exp_bits:], 2) if man_bits else 0
    bias = (1 << (exp_bits - 1)) - 1
    if e == (1 << exp_bits) - 1:
        return s * math.inf if m == 0 else math.nan
    if e == 0:
        return s * (m / (1 << man_bits)) * 2.0 ** (1 - bias)
    return s * (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)


def fp4_e2m1_values() -> list[float]:
    out = set()
    for e in range(4):
        for mbit in range(2):
            out.add((mbit / 2) * 2.0 ** 0 if e == 0 else (1 + mbit / 2) * 2.0 ** (e - 1))
    return sorted(out)
