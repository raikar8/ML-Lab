"""Render one week-like section (a scheduled week, a Python course module, Week 0 or an elective)."""
from __future__ import annotations

import streamlit as st

from . import content, notes, plan
from .ui import go_exercise, go_papers, lab_link, md, notes_panel, question_expander


def render_section(key: int | str, w: content.Week, default_day: int | None = None, reading: bool = True,
                   extra=None) -> None:
    label = content.section_label(key)
    if w.goal:
        st.markdown(f"**Goal.** {w.goal}")
    if w.lab in plan.LABS:
        lab_link(w.lab, f"Lab for this week: {plan.LABS[w.lab][0]}")

    options = [f"D{s.day} · {s.title}" for s in w.days] + ["Mini-project", "All questions"]
    if reading:
        options.append("Reading")
    done = {n.lesson for n in notes.all_notes()}
    marks = {f"D{s.day} · {s.title}": notes.lesson_id(key, s.day) in done for s in w.days}
    sec_key = f"sec-{label}"
    if default_day and default_day <= len(w.days):            # arriving from a link: open that day
        st.session_state[sec_key] = options[default_day - 1]
    if st.session_state.get(sec_key) not in options:
        st.session_state[sec_key] = options[0]
    section = st.segmented_control(
        "Section", options, key=sec_key, label_visibility="collapsed",
        format_func=lambda o: f"{o} ✎" if marks.get(o) else o) or options[0]
    st.caption("✎ = you've written notes for that lesson.")

    if section == "Mini-project":
        st.header("Mini-project")
        md(w.project or "_No project this week — the lab is the day 6 task._")
        notes_panel(notes.lesson_id(key, "project"), f"{label} · {w.title} · project")
    elif section == "Reading":
        st.header("Primary sources")
        st.caption("Read one per week and summarise it in five lines in your own words.")
        if st.button("Track these on the Papers page", icon=":material/article:"):
            go_papers(f"W{key}" if isinstance(key, int) else str(key))
        md((content.reading().get(key) if isinstance(key, int) else content.elective_reading().get(str(key)))
           or "_No reading for this section._")
    elif section == "All questions":
        st.header("All questions")
        st.caption("Answer out loud first, then open. ★ = high-yield (also used by the interview sprint).")
        for q in w.questions:
            question_expander(q)
    else:
        sec = w.days[options.index(section)]
        st.header(f"Day {sec.day} · {sec.title}")
        md(sec.body)
        if extra is not None:
            extra(key, sec.day)
        exs = content.exercises_for(key, sec.day)
        qs = [q for q in w.questions if q.day == sec.day]
        if exs:
            st.subheader("Code it")
            for ex in exs:
                c1, c2 = st.columns([0.75, 0.25], vertical_alignment="center")
                c1.markdown(f"**{ex.title}** · {ex.level} · ~{ex.minutes} min  \n:gray[`exercises/{ex.key}.py`]")
                if c2.button("Open exercise", key=f"ex-{ex.key}", width="stretch"):
                    go_exercise(ex.key)
        if qs:
            st.subheader("Check yourself")
            st.caption("Say your answer out loud (aim for 60–90 seconds), then open to compare.")
            for q in qs:
                question_expander(q)
        st.subheader("My notes")
        notes_panel(notes.lesson_id(key, sec.day), f"{label} · {w.title} · D{sec.day} {sec.title}", expanded=True)
