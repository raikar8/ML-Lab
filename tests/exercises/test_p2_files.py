import inspect
from pathlib import Path

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def test_jsonl_roundtrip(tmp_path):
    rows = [{"path": "a.wav", "speaker": "अदिति", "sec": 1.5}, {"path": "b.wav", "speaker": "bo", "sec": 2}]
    out = tmp_path / "sub" / "manifest.jsonl"
    assert m.write_jsonl(iter(rows), out) == 2
    assert out.read_text(encoding="utf-8").count("\n") == 2
    assert not out.with_suffix(".jsonl.tmp").exists()
    gen = m.read_jsonl(out)
    assert inspect.isgenerator(gen) and list(gen) == rows
    out.write_text('{"a": 1}\n\n  \n{"a": 2}\n', encoding="utf-8")
    assert [r["a"] for r in m.read_jsonl(out)] == [1, 2]


def test_atomic_write_keeps_old_file_on_error(tmp_path):
    out = tmp_path / "m.jsonl"
    m.write_jsonl([{"ok": 1}], out)

    def bad_rows():
        yield {"ok": 2}
        raise RuntimeError("crash mid-write")

    with pytest.raises(RuntimeError):
        m.write_jsonl(bad_rows(), out)
    assert list(m.read_jsonl(out)) == [{"ok": 1}]       # the original is untouched


def test_csv_mean(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text('file,snr_db\n"a, b.wav",10\nc.wav,\nd.wav,20\n', encoding="utf-8")
    assert m.csv_column_mean(p, "snr_db") == 15.0
    with pytest.raises(KeyError):
        m.csv_column_mean(p, "pesq")
    q = tmp_path / "e.csv"
    q.write_text("file,snr_db\nx,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        m.csv_column_mean(q, "snr_db")


def test_list_files(tmp_path):
    for rel in ["b/2.wav", "a/1.wav", "a/notes.txt", "c/d/3.wav"]:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
    (tmp_path / "dir.wav").mkdir()
    got = m.list_files(tmp_path, ".wav")
    assert [p.relative_to(tmp_path).as_posix() for p in got] == ["a/1.wav", "b/2.wav", "c/d/3.wav"]
    assert all(isinstance(p, Path) for p in got)
