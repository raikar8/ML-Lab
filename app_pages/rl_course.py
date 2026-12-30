import streamlit as st

from mlprep import content, notes
from mlprep.lesson_view import render_section
from mlprep.rl_viz import show as rl_viz

course = content.rl_course()
pre = st.session_state.pop("theory_week", None)
pre_day = st.session_state.pop("theory_day", None)

st.title("Reinforcement learning — from zero to RL for LLMs and agents")
st.markdown(
    "Assumes Python (P1–P4) and basic probability, no RL background. Four modules follow the canonical order of "
    "Sutton & Barto, David Silver's UCL course, Berkeley CS285 and Stanford CS234 — bandits and MDPs, deep value-based "
    "RL, policy optimisation, then offline RL, RLHF/DPO, RL with verifiable rewards (GRPO and its 2025–26 variants) and "
    "agentic RL — with live charts, from-scratch exercises and check-yourself questions. Module 4 deepens weeks 17–18.")
if not course:
    st.warning("The course content is missing (content/rl/).")
    st.stop()
keys = list(course)
lessons = [(k, s.day) for k in keys for s in course[k].days]
written = {n.lesson for n in notes.all_notes()}
n_done = sum(notes.lesson_id(k, dday) in written for k, dday in lessons)
st.progress(n_done / max(1, len(lessons)), text=f"Notes written for {n_done} of {len(lessons)} lessons")
st.info("**New to RL? Start with R0** (three short lessons, no prior knowledge, with a click-to-step agent). "
        "Order: R0 → R1 → R2 → R3 → R4 → week 17 (post-training).", icon=":material/flag:")
with st.expander("How to practise", icon=":material/lightbulb:"):
    st.markdown(
        "* Work each equation on paper for a 2–3 state example before reading the code.\n"
        "* The exercises implement every algorithm from scratch in NumPy/PyTorch with tiny environments, so they run "
        "on a laptop; Gymnasium, CleanRL and TRL are optional for the projects.\n"
        "* After each lesson, write **My notes** in your own words and rate your confidence. Low-confidence lessons "
        "are worth a second pass a few days later.")
if pre in keys:                                   # arriving from a link: select that module (and day)
    st.session_state["rl-module"] = pre
st.session_state.setdefault("rl-module", keys[0])
key = st.segmented_control("Module", keys, key="rl-module",
                           format_func=lambda k: f"{k} · {course[k].title.split('—')[-1].strip()}") or keys[0]
w = course[key]
st.divider()
st.header(w.title)
render_section(key, w, pre_day if key == pre else None, reading=False, extra=rl_viz)
