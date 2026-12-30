"""Open every page through the app's navigation and check it renders without exceptions."""
import os
import tempfile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MLPREP_PROGRESS", str(Path(tempfile.mkdtemp()) / "progress.json"))
os.environ.setdefault("MLPREP_NOTES", str(Path(tempfile.mkdtemp()) / "my_notes"))


def _pages():
    from mlprep.plan import LABS
    from mlprep.ui import PAGES
    paths = [p for p in PAGES.values() if (ROOT / p).exists()]
    paths += [v[1] for v in LABS.values() if (ROOT / v[1]).exists()]
    return paths


@pytest.mark.parametrize("path", _pages())
def test_page_renders(path):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    at.switch_page(path)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    # the page must actually render something (guards against a silent no-op, e.g. an unsupported Streamlit)
    assert len(at.title) + len(at.header) + len(at.markdown) > 0, f"{path} rendered nothing"


def test_theory_every_week_and_section():
    from mlprep import content
    for wk, w in content.weeks().items():
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
        at.run()
        at.session_state["theory_week"] = wk
        at.switch_page("app_pages/theory.py")
        at.run()
        assert not at.exception, (wk, [e.message for e in at.exception])


def test_theory_electives_and_reading():
    from mlprep import content
    from mlprep.ui import theory_page_for
    for key in list(content.extra_weeks()):
        for day in (None, 2):
            at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
            at.run()
            at.session_state["theory_week"] = key
            at.session_state["theory_day"] = day
            at.switch_page(theory_page_for(key))
            at.run()
            assert not at.exception, (key, [e.message for e in at.exception])
    assert len(content.reading()) == 27


def test_notes_roundtrip_and_page(tmp_path, monkeypatch):
    monkeypatch.setenv("MLPREP_NOTES", str(tmp_path / "n"))
    from mlprep import notes
    assert notes.lesson_id(5, 2) == "W05-D2" and notes.lesson_id("P1", 3) == "P1-D3"
    n = notes.save("P1-D3", "Python · P1 D3", "if/elif/else picks one branch", "why is `while` else useful?", 2)
    assert n.revisions == 1 and (tmp_path / "n" / "P1-D3.md").exists()
    n2 = notes.save("P1-D3", "Python · P1 D3", "updated", "", 4)
    assert n2.revisions == 2 and n2.created == n.created and notes.load("P1-D3").understood == "updated"
    notes.save("ex-p1_basics", "Exercise", "ok", "", 5)
    assert [x.track for x in notes.all_notes()] and "P1-D3" in notes.export_markdown(notes.all_notes())
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.switch_page("app_pages/notes.py")
    at.run()
    assert not at.exception and any("Lessons with notes" in m.label for m in at.metric)
    assert notes.save("P1-D3", "x", "  ", "", 3) is None and notes.load("P1-D3") is None


def test_notes_panel_saves_from_a_lesson(tmp_path, monkeypatch):
    monkeypatch.setenv("MLPREP_NOTES", str(tmp_path / "n"))
    from mlprep import notes
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.session_state["theory_week"] = 3
    at.session_state["theory_day"] = 1
    at.switch_page("app_pages/theory.py")
    at.run()
    at.text_area[0].input("Bias is error from wrong assumptions.")
    at.button(key="FormSubmitter:notes-W03-D1-Save notes").click()
    at.run()
    assert not at.exception
    assert notes.load("W03-D1").understood == "Bias is error from wrong assumptions."


def test_build_llm_every_step_renders():
    from mlprep import build
    for tk, track in build.tracks().items():
      for s in track.steps:
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
        at.run()
        at.session_state["build_step"] = f"{tk}:{s.sid}"
        at.switch_page("app_pages/build_llm.py")
        at.run()
        assert not at.exception, (tk, s.sid, [e.message for e in at.exception])


def test_rl_course_every_lesson_renders():
    from mlprep import content
    for key, w in content.rl_course().items():
        for s in w.days:
            at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180)
            at.run()
            at.session_state["theory_week"] = key
            at.session_state["theory_day"] = s.day
            at.switch_page("app_pages/rl_course.py")
            at.run()
            assert not at.exception, (key, s.day, [e.message for e in at.exception])
