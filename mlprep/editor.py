"""A real code editor for the exercise pages (Ace, via the streamlit-code-editor component).

Tab indents by 4 spaces, Shift+Tab dedents, Enter after a colon auto-indents, indent guides show the levels,
Ctrl+/ toggles comments and Ctrl+Enter submits. The text comes back to Python after a short pause in typing
(debounce) and when the editor loses focus, so the Save/Run buttons always see the current code.

Falls back to a plain text area if the component isn't installed or the user turned it off in Settings
(or when MLPREP_PLAIN_EDITOR=1, which the automated page tests use).
"""
from __future__ import annotations

import os

import streamlit as st

try:  # optional dependency
    from code_editor import code_editor as _ace
except Exception:  # noqa: BLE001
    _ace = None

TIPS = ("**Editor:** `Tab` indents 4 spaces · `Shift+Tab` dedents · Enter after `:` indents the next line · "
        "the faint vertical lines are indent guides · `Ctrl+/` comments a line · `Ctrl+Enter` (or ▶ Run) saves "
        "and runs the tests · `Ctrl+Z` undo · `Ctrl+F` find.")

_OPTIONS = {"tabSize": 4, "useSoftTabs": True, "navigateWithinSoftTabs": True, "displayIndentGuides": True,
            "highlightActiveLine": True, "showPrintMargin": True, "printMarginColumn": 100, "wrap": False,
            "showLineNumbers": True, "fontSize": 14, "behavioursEnabled": True, "enableAutoIndent": True}

_BUTTONS = [{"name": "Run", "feather": "Play", "primary": True, "hasText": True, "showWithIcon": True,
             "commands": ["submit"], "style": {"bottom": "0.44rem", "right": "0.4rem"}}]


def available() -> bool:
    return _ace is not None and os.environ.get("MLPREP_PLAIN_EDITOR") != "1"


def code_box(label: str, value: str, key: str, height: int = 420, plain: bool = False,
             lang: str = "python") -> tuple[str, bool]:
    """Show an editor for `value`. Returns (current_text, run_requested_from_inside_the_editor)."""
    if plain or not available():
        text = st.text_area(label, value, height=height, key=key)
        return text, False
    st.markdown(f"**{label}**")
    lines = max(12, height // 21)
    resp = _ace(value, lang=lang, theme="default", shortcuts="vscode", height=[lines, lines + 25],
                response_mode=["debounce", "blur"], options=_OPTIONS, buttons=_BUTTONS, key=key,
                props={"debounceChangePeriod": 400})
    state_key = f"{key}__text"
    if resp and resp.get("id"):
        st.session_state[state_key] = resp.get("text", value)
    text = st.session_state.get(state_key, value)
    run = bool(resp and resp.get("type") == "submit" and resp.get("id") != st.session_state.get(f"{key}__last"))
    if run:
        st.session_state[f"{key}__last"] = resp.get("id")
    st.caption(TIPS)
    return text, run


def reset(key: str) -> None:
    """Forget the editor's buffered text (after the file was replaced on disk)."""
    st.session_state.pop(f"{key}__text", None)
