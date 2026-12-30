"""
title: Collections — counting, de-duplicating, grouping and inverting
week: 0
day: 5
level: easy
time: 40
tags: python, beginner, collections, dict, set, course
core: yes

Write these with plain loops, dicts and sets first; then try a comprehension or `collections.Counter` version.

* `word_counts(text)` — lower-case words (split on whitespace, strip `.,;:!?"'()`) → count; skip empty words.
* `top_k(counts, k)` — the k most frequent `(word, count)` pairs, highest count first, ties in alphabetical order.
* `dedupe(xs)` — remove duplicates **keeping the first occurrence order**: `[3, 1, 3, 2, 1]` → `[3, 1, 2]`.
* `group_by_length(words)` — dict length → list of words in their original order.
* `invert(d)` — `{"a": 1, "b": 2, "c": 1}` → `{1: ["a", "c"], 2: ["b"]}` (keys in first-seen order, lists in order).
* `common_items(a, b)` — sorted list of items present in both lists, each once.
"""

def word_counts(text: str) -> dict[str, int]:
    """word_counts("The cat. the HAT!") == {"the": 2, "cat": 1, "hat": 1}"""
    raise NotImplementedError  # TODO: implement


def top_k(counts: dict[str, int], k: int) -> list[tuple[str, int]]:
    """top_k({"a": 2, "b": 3, "c": 2}, 2) == [("b", 3), ("a", 2)]"""
    raise NotImplementedError  # TODO: implement


def dedupe(xs: list) -> list:
    """dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]"""
    raise NotImplementedError  # TODO: implement


def group_by_length(words: list[str]) -> dict[int, list[str]]:
    """group_by_length(["ab", "c", "de"]) == {2: ["ab", "de"], 1: ["c"]}"""
    raise NotImplementedError  # TODO: implement


def invert(d: dict) -> dict:
    """invert({"a": 1, "b": 2, "c": 1}) == {1: ["a", "c"], 2: ["b"]}"""
    raise NotImplementedError  # TODO: implement


def common_items(a: list, b: list) -> list:
    """common_items([3, 1, 2, 2], [2, 3, 5]) == [2, 3]"""
    raise NotImplementedError  # TODO: implement
