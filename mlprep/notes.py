"""'My notes' — your own words about each lesson, kept as plain Markdown files in my_notes/.

One file per lesson (my_notes/P1-D3.md, my_notes/W05-D2.md, my_notes/ex-w02_softmax.md …):

    ---
    lesson: P1-D3
    title: Python course · P1 D3 · Control flow
    created: 2026-12-30 16:05
    updated: 2026-12-31 09:12
    confidence: 3
    revisions: 2
    ---
    ## What I understood
    …
    ## Still unclear / questions
    …

The folder is tracked by git on purpose: commit and push it and Claude can read your notes, see where your
confidence is low or what is still unclear, and improve the lessons. Set MLPREP_NOTES to keep it elsewhere.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .content import ROOT

UNDERSTOOD = "## What I understood"
UNCLEAR = "## Still unclear / questions"
CONFIDENCE = {1: "lost", 2: "shaky", 3: "okay", 4: "solid", 5: "could teach it"}


def notes_dir() -> Path:
    return Path(os.environ.get("MLPREP_NOTES", ROOT / "my_notes"))


@dataclass
class Note:
    lesson: str
    title: str
    understood: str
    unclear: str
    confidence: int
    created: str
    updated: str
    revisions: int

    @property
    def track(self) -> str:
        """'Python course', '27-week plan', 'Week 0', 'Electives', 'Exercises' or 'Coding interview'."""
        return track_of(self.lesson)


def track_of(lesson: str) -> str:
    if lesson.startswith("ex-"):
        return "Exercises"
    if lesson.startswith("cp-"):
        return "Coding interview"
    if lesson.startswith("BUILD"):
        return "Build an LLM"
    return {"P": "Python course", "R": "RL course", "W": "27-week plan", "F": "Week 0", "E": "Electives"}.get(lesson[:1], "Other")


def lesson_id(section: int | str, day: int | str | None = None) -> str:
    """Id for a theory lesson: (5, 2) → 'W05-D2'; ('P1', 3) → 'P1-D3'; ('E2', 'project') → 'E2-project'."""
    base = f"W{section:02d}" if isinstance(section, int) else str(section).upper()
    if day is None:
        return base
    return f"{base}-D{day}" if isinstance(day, int) else f"{base}-{day}"


def _path(lesson: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", lesson)
    return notes_dir() / f"{safe}.md"


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def parse(text: str, fallback_id: str = "") -> Note:
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        _, head, body = text.split("---", 2)
        for line in head.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    understood, unclear = body, ""
    if UNCLEAR in body:
        understood, unclear = body.split(UNCLEAR, 1)
    understood = understood.replace(UNDERSTOOD, "", 1)
    try:
        conf = int(meta.get("confidence", 3))
    except ValueError:
        conf = 3
    return Note(meta.get("lesson", fallback_id), meta.get("title", fallback_id), understood.strip(), unclear.strip(),
                min(5, max(1, conf)), meta.get("created", ""), meta.get("updated", ""),
                int(meta.get("revisions", "1") or 1))


def render(n: Note) -> str:
    return (f"---\nlesson: {n.lesson}\ntitle: {n.title}\ncreated: {n.created}\nupdated: {n.updated}\n"
            f"confidence: {n.confidence}\nrevisions: {n.revisions}\n---\n"
            f"{UNDERSTOOD}\n\n{n.understood.strip()}\n\n{UNCLEAR}\n\n{n.unclear.strip()}\n")


def load(lesson: str) -> Note | None:
    p = _path(lesson)
    if not p.exists():
        return None
    return parse(p.read_text(encoding="utf-8"), lesson)


def save(lesson: str, title: str, understood: str, unclear: str, confidence: int) -> Note | None:
    """Write (or update) a note; an empty note deletes the file. Returns the saved note (None if deleted)."""
    p = _path(lesson)
    old = load(lesson)
    if not understood.strip() and not unclear.strip():
        if p.exists():
            p.unlink()
        return None
    now = _now()
    n = Note(lesson, title, understood, unclear, int(confidence), old.created if old else now, now,
             (old.revisions + 1) if old else 1)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(n), encoding="utf-8")
    return n


def all_notes() -> list[Note]:
    d = notes_dir()
    if not d.exists():
        return []
    out = [parse(p.read_text(encoding="utf-8"), p.stem) for p in d.glob("*.md") if p.name != "README.md"]
    return sorted(out, key=lambda n: n.updated, reverse=True)


def export_markdown(notes: list[Note]) -> str:
    """One Markdown file with every note, weakest first — handy to attach in a chat with Claude."""
    lines = ["# My notes — ML Interview Lab", "",
             f"Exported {_now()} · {len(notes)} lessons · confidence 1 = lost … 5 = could teach it", ""]
    for n in sorted(notes, key=lambda n: (n.confidence, n.lesson)):
        lines += [f"## {n.title}  ·  `{n.lesson}`", "",
                  f"Confidence {n.confidence}/5 ({CONFIDENCE[n.confidence]}) · updated {n.updated} · "
                  f"{n.revisions} revision(s)", "", "**What I understood**", "", n.understood or "_(empty)_", ""]
        if n.unclear:
            lines += ["**Still unclear / questions**", "", n.unclear, ""]
    return "\n".join(lines)
