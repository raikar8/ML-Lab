"""
title: LLM apps D1 · A tool registry and the agent loop, by hand
week: 0
day: 1
level: medium
time: 45
tags: agents, tools, llm-apps, elective
core: yes

No framework, no network: a scripted fake model stands in for the LLM.

* `tool_schema(fn)` — a dict `{"name", "description", "parameters"}` where description is the docstring's first line and
  parameters is a JSON-Schema object: `{"type": "object", "properties": {name: {"type": T}}, "required": [...]}` with
  T from the annotation (`str`→"string", `int`→"integer", `float`→"number", `bool`→"boolean"); parameters without a
  default are required. Use `inspect.signature`.
* `ToolRegistry` — `register(fn)` (usable as a decorator; returns fn), `schemas()` (list), `call(name, arguments)`:
  `KeyError`-style message for unknown tools returned as the string `"error: unknown tool <name>"`; any exception
  inside the tool returns `"error: <message>"` (never raises).
* `run_agent(model, registry, messages, max_steps=6)` — the loop: `reply = model(messages, registry.schemas())` returns a
  dict `{"content": str, "tool_calls": [{"id", "name", "arguments"}]}`; append `{"role": "assistant", **reply}`; if there
  are no tool calls return `reply["content"]`; otherwise append one `{"role": "tool", "tool_call_id": id, "content":
  str(result)}` per call and loop. Raise `RuntimeError` after `max_steps` model calls without a final answer.
"""
import inspect

_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def tool_schema(fn) -> dict:
    sig = inspect.signature(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        props[name] = {"type": _TYPES.get(p.annotation, "string")}
        if p.default is inspect.Parameter.empty:
            required.append(name)
    doc = (inspect.getdoc(fn) or "").splitlines()
    return {"name": fn.__name__, "description": doc[0] if doc else "",
            "parameters": {"type": "object", "properties": props, "required": required}}


class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self, fn):
        self.tools[fn.__name__] = fn
        return fn

    def schemas(self) -> list:
        return [tool_schema(f) for f in self.tools.values()]

    def call(self, name: str, arguments: dict):
        if name not in self.tools:
            return f"error: unknown tool {name}"
        try:
            return self.tools[name](**arguments)
        except Exception as e:  # noqa: BLE001 — errors go back to the model
            return f"error: {e}"


def run_agent(model, registry, messages, max_steps: int = 6):
    for _ in range(max_steps):
        reply = model(messages, registry.schemas())
        messages.append({"role": "assistant", **reply})
        if not reply.get("tool_calls"):
            return reply["content"]
        for call in reply["tool_calls"]:
            result = registry.call(call["name"], call["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})
    raise RuntimeError("agent did not finish within max_steps")
