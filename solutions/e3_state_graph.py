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


# given
class Interrupt(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value


# given
_RESUME: list = []


# given
def interrupt(value):
    """Pause the graph; when resumed, return the human's answer instead."""
    if _RESUME:
        return _RESUME.pop()
    raise Interrupt(value)


class StateGraph:
    def __init__(self, reducers=None):
        self.reducers = dict(reducers or {})
        self.nodes, self.edges, self.routers = {}, {}, {}

    def add_node(self, name, fn):
        if name in self.nodes or name in (START, END):
            raise ValueError(f"bad or duplicate node name {name!r}")
        self.nodes[name] = fn
        return self

    def add_edge(self, src, dst):
        self.edges[src] = dst
        return self

    def add_conditional_edges(self, src, router):
        self.routers[src] = router
        return self

    def compile(self, checkpointer=None):
        known = set(self.nodes) | {START, END}
        for s, d in self.edges.items():
            if s not in known or d not in known:
                raise ValueError(f"edge {s}->{d} mentions an unknown node")
        for s in self.routers:
            if s not in known:
                raise ValueError(f"router on unknown node {s}")
        if START not in self.edges and START not in self.routers:
            raise ValueError("START has no outgoing edge")
        return CompiledGraph(self, checkpointer)


class CompiledGraph:
    def __init__(self, g, checkpointer):
        self.g, self.cp = g, checkpointer

    def apply(self, state, update):
        new = dict(state)
        for k, v in (update or {}).items():
            red = self.g.reducers.get(k)
            new[k] = red(new.get(k), v) if red else v
        return new

    def next_of(self, node, state):
        if node in self.g.routers:
            return self.g.routers[node](state)
        return self.g.edges.get(node, END)

    def save(self, thread_id, state, nxt, interrupt_value=None):
        if self.cp is None or thread_id is None:
            return
        entry = {"state": copy.deepcopy(state), "next": nxt}
        if interrupt_value is not None:
            entry["interrupt"] = interrupt_value
        self.cp.setdefault(thread_id, []).append(entry)

    def get_state(self, thread_id):
        return self.cp[thread_id][-1]

    def run_from(self, node, state, thread_id, recursion_limit):
        steps = 0
        while node != END:
            steps += 1
            if steps > recursion_limit:
                raise RecursionError("recursion limit reached")
            try:
                update = self.g.nodes[node](copy.deepcopy(state))
            except Interrupt as it:
                self.save(thread_id, state, node, it.value)
                return {"__interrupt__": it.value}
            state = self.apply(state, update)
            node = self.next_of(node, state)
            self.save(thread_id, state, node)
        return state

    def invoke(self, state, thread_id=None, recursion_limit=25):
        state = copy.deepcopy(state)
        return self.run_from(self.next_of(START, state), state, thread_id, recursion_limit)

    def resume(self, thread_id, answer, recursion_limit=25):
        cp = self.get_state(thread_id)
        _RESUME.append(answer)
        try:
            return self.run_from(cp["next"], copy.deepcopy(cp["state"]), thread_id, recursion_limit)
        finally:
            _RESUME.clear()
