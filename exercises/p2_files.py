"""
title: Files — JSON Lines, atomic writes and a CSV summary
week: 0
day: 1
level: easy
time: 40
tags: python, files, json, csv, pathlib, course
core: yes

* `write_jsonl(rows, path)` — write one JSON object per line (UTF-8). Write **atomically**: write to
  `path.with_suffix(path.suffix + ".tmp")` first, then `Path.replace` it over `path`, so a crash never leaves half a file.
  Create missing parent folders. Return the number of rows written.
* `read_jsonl(path)` — a **generator** yielding each row as a dict; skip blank lines.
* `csv_column_mean(path, column)` — the mean of a numeric column in a CSV with a header row (use `csv.DictReader`);
  values are strings in the file, so convert them; empty cells are skipped; `KeyError` if the column doesn't exist;
  `ValueError` if there are no values.
* `list_files(root, suffix)` — sorted list of paths (as `Path`) of files below `root` (recursively) ending in `suffix`.
"""

import csv

import json

from pathlib import Path

def write_jsonl(rows, path) -> int:
    raise NotImplementedError  # TODO: implement


def read_jsonl(path):
    raise NotImplementedError  # TODO: implement


def csv_column_mean(path, column: str) -> float:
    raise NotImplementedError  # TODO: implement


def list_files(root, suffix: str) -> list:
    raise NotImplementedError  # TODO: implement
