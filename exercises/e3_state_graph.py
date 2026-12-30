"""
title: LLM apps D3–D4 · Build LangGraph's core: state, reducers, edges, checkpoints, interrupts
week: 0
day: 3
level: hard
time: 75
tags: agents, langgraph, state-machine, elective
core: yes

Rebuild the essentials of LangGraph's `StateGraph` in plain Python (the API mirrors LangGraph's).

* `START`, `END` (given) — sentinel node names.
* `StateGraph(reducers=None)` — `reducers` maps state keys to functions `f(old, update) -> new` (keys without a reducer are
  overwritten). `add_node(name, fn)` (fn(state) → dict of updates; `ValueError` on duplicates or reserved names),
  `add_edge(src, dst)`, `add_conditional_edges(src, router)` (router(state) → a node name or END), `compile(checkpointer=None)`.
* `compile` returns a `CompiledGraph`; `ValueError` if an edge mentions an unknown node or START has no edge.
* `CompiledGraph.invoke(state, thread_id=None, recursion_limit=25)` — run node by node from START's target: apply the node's
  updates through the reducers, then follow its conditional router or fixed edge; stop at END and return the final state
  (a new dict; never mutate the input). Raise `RecursionError` after `recursion_limit` node executions.
* **Checkpoints**: with a checkpointer (any dict), after every node save `{"state": copy, "next": next_node}` under
  `thread_id` (append to a list). `get_state(thread_id)` → the latest checkpoint.
* **Interrupts**: a node may call `interrupt(value)` (given; raises `Interrupt`). `invoke` then saves a checkpoint with
  `"next"` = the interrupted node and `"interrupt"` = value, and returns `{"__interrupt__": value}`. `resume(thread_id,
  answer)` re-runs that node **from the start** with `interrupt` returning `answer` this time, then continues.
"""

import copy

START, END = "__start__", "__end__"

class Interrupt(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value

_RESUME: list = []

def interrupt(value):
    """Pause the graph; when resumed, return the human's answer instead."""
    if _RESUME:
        return _RESUME.pop()
    raise Interrupt(value)

class StateGraph:
    def __init__(self, reducers=None):
        raise NotImplementedError  # TODO: implement

    def add_node(self, name, fn):
        raise NotImplementedError  # TODO: implement

    def add_edge(self, src, dst):
        raise NotImplementedError  # TODO: implement

    def add_conditional_edges(self, src, router):
        raise NotImplementedError  # TODO: implement

    def compile(self, checkpointer=None):
        raise NotImplementedError  # TODO: implement


class CompiledGraph:
    def __init__(self, g, checkpointer):
        raise NotImplementedError  # TODO: implement

    def apply(self, state, update):
        raise NotImplementedError  # TODO: implement

    def next_of(self, node, state):
        raise NotImplementedError  # TODO: implement

    def save(self, thread_id, state, nxt, interrupt_value=None):
        raise NotImplementedError  # TODO: implement

    def get_state(self, thread_id):
        raise NotImplementedError  # TODO: implement

    def run_from(self, node, state, thread_id, recursion_limit):
        raise NotImplementedError  # TODO: implement

    def invoke(self, state, thread_id=None, recursion_limit=25):
        raise NotImplementedError  # TODO: implement

    def resume(self, thread_id, answer, recursion_limit=25):
        raise NotImplementedError  # TODO: implement
