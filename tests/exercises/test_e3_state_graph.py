import operator

import pytest

from helpers import key_of, load

m = load(key_of(__file__))


def build(cp=None):
    g = m.StateGraph(reducers={"notes": operator.add})
    g.add_node("research", lambda s: {"notes": [f"note{len(s['notes'])}"]})
    g.add_node("write", lambda s: {"answer": "/".join(s["notes"])})
    g.add_edge(m.START, "research")
    g.add_conditional_edges("research", lambda s: "write" if len(s["notes"]) >= 3 else "research")
    g.add_edge("write", m.END)
    return g.compile(checkpointer=cp)


def test_loop_with_reducer_and_no_mutation():
    start = {"notes": [], "q": "mla"}
    out = build().invoke(start)
    assert out["answer"] == "note0/note1/note2" and out["q"] == "mla" and start == {"notes": [], "q": "mla"}


def test_validation_and_recursion_limit():
    g = m.StateGraph()
    g.add_node("a", lambda s: {})
    with pytest.raises(ValueError):
        g.add_node("a", lambda s: {})
    g.add_edge("a", "missing")
    with pytest.raises(ValueError):
        g.compile()
    g2 = m.StateGraph(); g2.add_node("a", lambda s: {}); g2.add_edge("a", "a")
    with pytest.raises(ValueError):
        g2.compile()                                    # START has no edge
    g2.add_edge(m.START, "a")
    with pytest.raises(RecursionError):
        g2.compile().invoke({}, recursion_limit=10)


def test_checkpoints_per_thread():
    cp = {}
    graph = build(cp)
    graph.invoke({"notes": []}, thread_id="t1")
    assert len(cp["t1"]) == 4 and graph.get_state("t1")["next"] == m.END
    assert graph.get_state("t1")["state"]["answer"] == "note0/note1/note2"
    assert "t2" not in cp


def test_interrupt_and_resume_reruns_node():
    calls = []

    def approve(s):
        calls.append("approve")
        ok = m.interrupt({"action": "schedule", "date": s["date"]})
        return {"approved": ok}

    g = m.StateGraph()
    g.add_node("plan", lambda s: {"date": "2027-01-05"})
    g.add_node("approve", approve)
    g.add_node("do", lambda s: {"done": s["approved"]})
    g.add_edge(m.START, "plan"); g.add_edge("plan", "approve"); g.add_edge("approve", "do"); g.add_edge("do", m.END)
    cp = {}
    graph = g.compile(checkpointer=cp)
    paused = graph.invoke({}, thread_id="u")
    assert paused == {"__interrupt__": {"action": "schedule", "date": "2027-01-05"}}
    assert graph.get_state("u")["next"] == "approve"
    final = graph.resume("u", True)
    assert final["done"] is True and calls == ["approve", "approve"]     # the node re-ran from its start
