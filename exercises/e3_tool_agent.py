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
    raise NotImplementedError  # TODO: implement


class ToolRegistry:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def register(self, fn):
        raise NotImplementedError  # TODO: implement

    def schemas(self) -> list:
        raise NotImplementedError  # TODO: implement

    def call(self, name: str, arguments: dict):
        raise NotImplementedError  # TODO: implement


def run_agent(model, registry, messages, max_steps: int = 6):
    raise NotImplementedError  # TODO: implement
