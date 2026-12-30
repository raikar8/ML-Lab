import streamlit as st

from mlprep import content
from mlprep.lesson_view import render_section
from mlprep.ui import PAGES

opt = content.optional_weeks()
keys = list(opt)
pre = st.session_state.pop("theory_week", None)
pre_day = st.session_state.pop("theory_day", None)

BLURB = {
    "F0": "Maths, Python and NumPy refreshers before week 1 — take the diagnostic to see which days you need.",
    "E1": "Recommender systems: matrix factorisation, two-tower retrieval, ranking and evaluation.",
    "E2": "Python internals, OOP & software engineering: the GIL and concurrency, the object model, OOP done well, "
          "SOLID and design patterns, testing and code quality.",
    "E3": "LangChain & LangGraph: the agent loop by hand, LangChain 1.x and create_agent, LangGraph state graphs, "
          "persistence, human-in-the-loop, multi-agent, testing and evals.",
    "E4": "Behavioural, values, safety and research rounds: a STAR story bank mapped to published frameworks, AI-lab "
          "values rounds, safety and alignment theory, paper defence, and the audio/automotive domain deep dive.",
}

st.title("Week 0 & electives")
st.markdown("Optional sections outside the 27-week schedule. Study them whenever they're relevant — their "
            "questions can join your review deck (toggle on the Review page).")
st.page_link(PAGES["python_course"], label="Learning Python from scratch? Start with the Python course",
             icon=":material/school:")
cols = st.columns(len(keys))
for c, k in zip(cols, keys):
    with c.container(border=True):
        st.markdown(f"**{k} · {opt[k].title.replace('Elective — ', '')}**")
        st.caption(BLURB.get(k, opt[k].goal[:140]))
if pre in keys:
    st.session_state["elective-pick"] = pre
st.session_state.setdefault("elective-pick", "E2" if "E2" in keys else keys[0])
key = st.segmented_control("Section", keys, key="elective-pick",
                           format_func=lambda k: f"{k} · {opt[k].title.replace('Elective — ', '')}") or keys[0]
w = opt[key]
st.divider()
st.header(w.title)
st.caption("Week 0 · optional foundations before week 1" if key.startswith("F") else
           "Elective · outside the schedule")
render_section(key, w, pre_day if key == pre else None)
