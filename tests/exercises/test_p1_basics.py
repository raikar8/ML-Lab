import math

from helpers import key_of, load

m = load(key_of(__file__))


def test_celsius_to_fahrenheit():
    assert m.celsius_to_fahrenheit(100) == 212.0
    assert m.celsius_to_fahrenheit(0) == 32.0
    assert math.isclose(m.celsius_to_fahrenheit(-40), -40.0)
    assert math.isclose(m.celsius_to_fahrenheit(36.6), 97.88)


def test_is_leap_year():
    for y, want in [(2024, True), (1900, False), (2000, True), (2026, False), (2100, False), (1996, True)]:
        assert m.is_leap_year(y) is want, y


def test_format_duration():
    assert m.format_duration(3725) == "1h 02m 05s"
    assert m.format_duration(59) == "0h 00m 59s"
    assert m.format_duration(0) == "0h 00m 00s"
    assert m.format_duration(36000) == "10h 00m 00s"


def test_initials():
    assert m.initials("ada  lovelace") == "A.L."
    assert m.initials("Grace Brewster Hopper") == "G.B.H."
    assert m.initials("  guido ") == "G."


def test_is_palindrome():
    assert m.is_palindrome("A man, a plan, a canal: Panama")
    assert not m.is_palindrome("speech")
    assert m.is_palindrome("") and m.is_palindrome("No 'x' in Nixon")
