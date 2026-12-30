import datetime as dt

import streamlit as st

from mlprep import content, plan, progress
from mlprep.content import PHASES
from mlprep.lesson_view import render_section
from mlprep.ui import PAGES, data

d = data()
weeks = content.weeks()
start = progress.start_date(d)
cur = plan.week_day_for(start, dt.date.today())

default_week = st.session_state.pop("theory_week", None) or (cur[0] if cur else 1)
default_day = st.session_state.pop("theory_day", None)
if not isinstance(default_week, int) or default_week not in weeks:   # P/F/E keys have their own pages
    default_week = cur[0] if cur else 1

keys = list(weeks)
week = st.sidebar.selectbox("Week", keys, index=keys.index(default_week),
                            format_func=lambda k: f"W{k:02d} · {weeks[k].title}", key="theory_week_sel")
with st.sidebar:
    st.page_link(PAGES["python_course"], label="Python course (zero → advanced)", icon=":material/school:")
    st.page_link(PAGES["electives"], label="Week 0 & electives (OOP, internals…)", icon=":material/extension:")
w = weeks[week]
st.caption(f"Phase {w.phase} · {PHASES[w.phase][0]} · Week {week} · starts {plan.date_for(start, week, 1):%d %b %Y}")
st.title(w.title)
if week <= 2:
    st.info("Weeks 1–2 assume you can already write Python. New to it, or rusty on classes and the data model? "
            "Work through the **Python course** first — it starts from zero.", icon=":material/school:")
render_section(week, w, default_day)
