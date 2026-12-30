import streamlit as st

from mlprep import content, notes
from mlprep.lesson_view import render_section

course = content.python_course()
pre = st.session_state.pop("theory_week", None)
pre_day = st.session_state.pop("theory_day", None)

st.title("Python course — from zero to advanced")
st.markdown(
    "Written for someone who has never programmed in Python. Every lesson explains the idea, shows small "
    "examples you can type in yourself (with their output), points out the mistakes beginners make, and ends "
    "with exercises and check-yourself questions. Do the modules in order; each lesson is 1–2 hours.")
if not course:
    st.warning("The course content is missing (content/python/).")
    st.stop()
keys = list(course)
lessons = [(k, s.day) for k in keys for s in course[k].days]
written = {n.lesson for n in notes.all_notes()}
n_done = sum(notes.lesson_id(k, dday) in written for k, dday in lessons)
st.progress(n_done / max(1, len(lessons)), text=f"Notes written for {n_done} of {len(lessons)} lessons")
with st.expander("How to practise", icon=":material/lightbulb:"):
    st.markdown(
        "* Type every example yourself in a Python prompt (`python` in a terminal, or `python -i`) — don't "
        "copy-paste. Predict the output first, then run it.\n"
        "* Do the exercises in the app's editor (Tab indents by 4 spaces) or in VS Code; **Run tests** tells you "
        "what's still wrong.\n"
        "* After each lesson, write **My notes** in your own words and rate your confidence. Low-confidence lessons "
        "are worth a second pass a few days later.")
if pre in keys:                                   # arriving from a link: select that module (and day)
    st.session_state["py-module"] = pre
st.session_state.setdefault("py-module", keys[0])
key = st.segmented_control("Module", keys, key="py-module",
                           format_func=lambda k: f"{k} · {course[k].title.split('—')[-1].strip()}") or keys[0]
w = course[key]
st.divider()
st.header(w.title)
render_section(key, w, pre_day if key == pre else None, reading=False)
