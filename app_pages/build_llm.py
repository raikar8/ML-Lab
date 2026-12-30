import streamlit as st

from mlprep import build, content, notes
from mlprep.ui import go_exercise, md, notes_panel

TRACKS = {"transformer": "Transformer → 2026 architectures", "training": "Train a small LLM",
          "ssm": "State space models → Mamba → hybrids",
          "inference": "Inference engineering", "compression": "Compression & efficient fine-tuning"}
all_tracks = build.tracks()
pre = st.session_state.pop("build_step", None)            # "S03" or "ssm:S03"
pre_track = st.session_state.pop("build_track", None)
if pre and ":" in pre:
    pre_track, pre = pre.split(":", 1)

st.title("Build an LLM")
keys = [k for k in TRACKS if k in all_tracks]
if not keys:
    st.error("No Build tracks found: the folder `content/build/` is missing or empty. Download the latest version of "
             "the repository (it holds transformer.md, ssm.md, inference.md and compression.md).")
    st.stop()
if pre_track in keys:
    st.session_state["build-track"] = pre_track
st.session_state.setdefault("build-track", keys[0])
tkey = st.segmented_control("Track", keys, format_func=TRACKS.get, key="build-track") or keys[0]
track = all_tracks[tkey]
steps = track.steps
st.markdown(f"**{track.title}.** {track.goal}")
with st.expander("How this track works", icon=":material/lightbulb:"):
    st.markdown(
        "* **One idea per step.** Each step adds one class to the `tiny_tf` package, either by subclassing a class you "
        "already have (MHA → GQA → sliding window) or by composing parts (a `Block` takes any attention, FFN and "
        "norm). `ModelConfig` plus registries build any variant by name.\n"
        "* **Paper → code.** Each step cites the paper it comes from, writes the key equation, and maps every symbol "
        "to a line of the reference code shown beside it.\n"
        "* **Proof by reduction.** The new class must reproduce the previous one when its new knob is switched off "
        "(GQA with as many KV heads as heads *is* MHA; one expert *is* a dense FFN; one loop *is* a plain stack). "
        "The exercises' tests check exactly that.\n"
        "* **See what it buys.** Each step has a live chart of what changes: memory, compute, gradients, "
        "attention patterns.\n"
        "* **Before you start:** the Python course module P3 (OOP) and week 5 (tensors, autograd). Harvard's "
        "[TinyTorch](https://mlsysbook.ai/tinytorch/) modules 10–13 (tokenization, embeddings, attention, transformers) "
        "are a good from-NumPy warm-up.")
written = {n.lesson for n in notes.all_notes()}


def note_id(sid: str) -> str:
    return notes.lesson_id("BUILD", sid if tkey == "transformer" else f"{tkey}-{sid}")

labels = [f"{s.sid} · {s.title}" for s in steps]
step_key = f"build-step-{tkey}"
if pre:
    match = next((l for l, s in zip(labels, steps) if s.sid == pre), None)
    if match:
        st.session_state[step_key] = match
if st.session_state.get(step_key) not in labels:
    st.session_state[step_key] = labels[0]
choice = st.selectbox("Step", labels, key=step_key,
                      format_func=lambda l: l + (" ✎" if note_id(l[:3]) in written else ""))
s = steps[labels.index(choice)]

st.header(f"{s.sid} · {s.title}")
meta = []
if s.tier:
    meta.append(f"Interview tier: **{s.tier}**")
if s.paper:
    meta.append(f"Paper: [{s.paper}]({s.paper_url})" if s.paper_url else f"Paper: {s.paper}")
st.markdown(" · ".join(meta))

left, right = st.columns([0.55, 0.45], gap="large")
with left:
    md(s.body)
with right:
    if s.code:
        st.subheader("The reference code")
        st.caption("This is the actual `tiny_tf` source the tests run against. Read it next to the equation, then "
                   "write your own version in the exercise.")
        for dotted in s.code:
            with st.expander(f"`{dotted}`", expanded=dotted == s.code[0]):
                st.code(build.source_of(dotted), language="python")
    ex = content.exercises().get(s.exercise) if s.exercise else None
    if ex:
        st.subheader("Code it yourself")
        st.markdown(f"**{ex.title}** · {ex.level} · ~{ex.minutes} min")
        if st.button("Open exercise", key=f"build-ex-{s.sid}", type="primary", icon=":material/code:"):
            go_exercise(ex.key)

if s.viz in __import__("mlprep.build_viz", fromlist=["VIZ"]).VIZ:
    from mlprep.build_viz import VIZ
    st.subheader("See what it changes")
    VIZ[s.viz]()

st.subheader("My notes")
notes_panel(note_id(s.sid), f"Build an LLM · {TRACKS[tkey]} · {s.sid} {s.title}", expanded=True)
