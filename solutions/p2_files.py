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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def csv_column_mean(path, column: str) -> float:
    total, count = 0.0, 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise KeyError(column)
        for row in reader:
            cell = row[column].strip()
            if cell:
                total += float(cell)
                count += 1
    if count == 0:
        raise ValueError(f"no values in column {column!r}")
    return total / count


def list_files(root, suffix: str) -> list:
    return sorted(p for p in Path(root).rglob(f"*{suffix}") if p.is_file())
