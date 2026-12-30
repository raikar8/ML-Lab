"""Deep check: render every lesson day, exercise, coding problem, design and C++ exercise through the real app.

The normal test suite opens every page once; this goes through every item on those pages. Slower (several minutes).

    python tools/verify_app.py            # prints a summary and exits non-zero on any failure
"""
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLPREP_PROGRESS", str(Path(tempfile.mkdtemp()) / "progress.json"))
os.environ.setdefault("MLPREP_NOTES", str(Path(tempfile.mkdtemp()) / "my_notes"))
os.environ.setdefault("MLPREP_PLAIN_EDITOR", "1")

from streamlit.testing.v1 import AppTest  # noqa: E402

from mlprep import coding, content  # noqa: E402
from mlprep.ui import theory_page_for  # noqa: E402

failures: list[str] = []
counts: dict[str, int] = {}


def visit(kind: str, label: str, page: str, state: dict | None = None, after=None) -> None:
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
    at.run()
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.switch_page(page)
    at.run()
    if after is not None and not at.exception:
        after(at)
        at.run()
    counts[kind] = counts.get(kind, 0) + 1
    if at.exception:
        failures.append(f"{kind} {label}: {[e.message for e in at.exception][:2]}")


def main() -> int:
    t0 = time.time()
    # every day of every scheduled week, plus the project section
    for wk, w in content.weeks().items():
        for day in [s.day for s in w.days]:
            visit("week day", f"W{wk} D{day}", "app_pages/theory.py", {"theory_week": wk, "theory_day": day})
    # every lesson of the Python course, RL course, Week 0 and electives
    for key, w in content.extra_weeks().items():
        for day in [s.day for s in w.days]:
            visit("course lesson", f"{key} D{day}", theory_page_for(key), {"theory_week": key, "theory_day": day})
    # every exercise
    for key in content.exercises():
        visit("exercise", key, "app_pages/exercises.py", {"exercise_key": key})
    # every coding-interview problem
    for key in coding.problems():
        visit("coding problem", key, "app_pages/coding.py", {"coding_key": key})
    # every system design
    import re
    slugs = re.findall(r"^## ([a-z0-9-]+) \|", (ROOT / "content" / "system_design.md").read_text(encoding="utf-8"), re.M)
    for slug in slugs:
        visit("design", slug, "app_pages/designs.py",
              after=lambda at, s=slug: next(b for b in at.selectbox if b.label == "Design").set_value(s))
    # every C++ exercise
    cpp = sorted(p.stem for p in (ROOT / "cpp" / "solutions").glob("*.hpp"))
    for key in cpp:
        visit("C++ exercise", key, "app_pages/cpp.py",
              after=lambda at, k=key: next(b for b in at.selectbox if b.label == "Exercise").set_value(k))
    print(f"rendered in {time.time() - t0:.0f} s:", ", ".join(f"{n} × {k}" for k, n in counts.items()))
    for f in failures:
        print("FAIL", f)
    print("OK" if not failures else f"{len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
