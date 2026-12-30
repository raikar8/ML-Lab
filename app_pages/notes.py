import streamlit as st

from mlprep import notes
from mlprep.ui import go_coding, go_exercise, go_theory, md

st.title("My notes")
st.markdown(
    "Everything you've written under **My notes** in the lessons, exercises and coding problems. Each note is a "
    "Markdown file in `my_notes/` (one per lesson). To get feedback, commit and push that folder — or download "
    "the export below and attach it — and ask Claude to *review my notes*: it reads what you understood, where "
    "your confidence is low and what's still unclear, then corrects misunderstandings and improves the lessons.")

all_n = notes.all_notes()
if not all_n:
    st.info("No notes yet. Open any lesson (Python course, Theory, electives) and fill in **My notes** at the "
            "bottom of the page.", icon=":material/edit_note:")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Lessons with notes", len(all_n))
c2.metric("Low confidence (1–2)", sum(n.confidence <= 2 for n in all_n))
c3.metric("Open questions", sum(bool(n.unclear) for n in all_n))
c4.metric("Average confidence", f"{sum(n.confidence for n in all_n) / len(all_n):.1f} / 5")

st.download_button("Download all notes (Markdown)", notes.export_markdown(all_n), "my_notes_export.md",
                   "text/markdown", icon=":material/download:")

with st.sidebar:
    st.subheader("Filter")
    tracks = sorted({n.track for n in all_n})
    tr = st.multiselect("Where", tracks)
    low = st.toggle("Only low confidence (1–2)")
    open_q = st.toggle("Only notes with open questions")
    q = st.text_input("Search", placeholder="e.g. generator")
    order = st.radio("Sort", ["Recently updated", "Lowest confidence first"])

view = [n for n in all_n if (not tr or n.track in tr) and (not low or n.confidence <= 2)
        and (not open_q or n.unclear) and (not q or q.lower() in (n.title + n.understood + n.unclear).lower())]
if order.startswith("Lowest"):
    view.sort(key=lambda n: (n.confidence, n.lesson))
st.caption(f"{len(view)} of {len(all_n)} notes")


def open_lesson(n: notes.Note) -> None:
    if n.lesson.startswith("ex-"):
        go_exercise(n.lesson[3:])
    elif n.lesson.startswith("cp-"):
        go_coding(n.lesson[3:])
    elif n.lesson.startswith("BUILD-"):
        rest = n.lesson.split("-", 1)[1]
        st.session_state["build_step"] = rest.replace("-", ":", 1) if "-" in rest else rest
        st.switch_page("app_pages/build_llm.py")
    else:
        sec, _, day = n.lesson.partition("-")
        key = int(sec[1:]) if sec.startswith("W") else sec
        go_theory(key, int(day[1:]) if day.startswith("D") else None)


for n in view:
    with st.container(border=True):
        a, b = st.columns([0.8, 0.2], vertical_alignment="center")
        a.markdown(f"**{n.title}**  \n:gray[{n.track} · confidence {n.confidence}/5 "
                   f"({notes.CONFIDENCE[n.confidence]}) · updated {n.updated} · {n.revisions} revision(s)]")
        if b.button("Open lesson", key=f"open-{n.lesson}", width="stretch"):
            open_lesson(n)
        md(n.understood or "_(nothing under 'what I understood')_")
        if n.unclear:
            st.markdown("**Still unclear**")
            md(n.unclear)
