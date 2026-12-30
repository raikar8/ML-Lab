"""Build tracks (content/build/*.md): incremental, code-first lessons with a paper→code panel per step.

Format: front matter (title, goal), then sections

    ## S01 · Title
    paper: Authors, "Title", Venue Year | https://...
    code: tiny_tf.module.Name, tiny_tf.module.other
    exercise: t01_attention
    viz: attention
    tier: code from memory

    body markdown …
"""
from __future__ import annotations

import importlib
import inspect
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .content import ROOT, _frontmatter

BUILD_DIR = ROOT / "content" / "build"
_STEP = re.compile(r"^## S(\d+) · (.+)$", re.M)
META_KEYS = ("paper", "code", "exercise", "viz", "tier")


@dataclass
class Step:
    num: int
    title: str
    body: str
    paper: str = ""
    paper_url: str = ""
    code: list[str] = field(default_factory=list)
    exercise: str = ""
    viz: str = ""
    tier: str = ""

    @property
    def sid(self) -> str:
        return f"S{self.num:02d}"


@dataclass
class Track:
    key: str
    title: str
    goal: str
    steps: list[Step]


def parse_track(path) -> Track:
    meta, body = _frontmatter(path.read_text(encoding="utf-8"))
    marks = list(_STEP.finditer(body))
    steps = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        lines = body[m.end():end].strip("\n").splitlines()
        info: dict[str, str] = {}
        while lines and ":" in lines[0] and lines[0].split(":", 1)[0].strip() in META_KEYS:
            k, v = lines.pop(0).split(":", 1)
            info[k.strip()] = v.strip()
        paper, _, url = info.get("paper", "").partition("|")
        steps.append(Step(int(m.group(1)), m.group(2).strip(), "\n".join(lines).strip(), paper.strip(), url.strip(),
                          [c.strip() for c in info.get("code", "").split(",") if c.strip()],
                          info.get("exercise", ""), info.get("viz", ""), info.get("tier", "")))
    return Track(path.stem, meta.get("title", path.stem), meta.get("goal", ""), steps)


@lru_cache(maxsize=1)
def tracks() -> dict[str, Track]:
    return {p.stem: parse_track(p) for p in sorted(BUILD_DIR.glob("*.md"))}


def source_of(dotted: str) -> str:
    """Source code of `package.module.Name` (or a method `package.module.Class.method`)."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return inspect.getsource(obj)
    raise ImportError(dotted)
