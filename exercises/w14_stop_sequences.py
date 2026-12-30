"""
title: Streaming stop-sequence detector (never emit text that might be the start of a stop string)
week: 14
day: 5
level: medium
time: 25
tags: llm-serving, streaming, strings, inference, interview-format
core: yes

Reported in 2026 as a Microsoft AI interview problem ("stop-token streaming detection") and a real piece of every LLM
serving stack (OpenAI-style `stop` parameters). Tokens arrive as text chunks of any length; a stop string can be split
across chunks. You must stream text to the user as early as possible, but **never** show any part of a stop string.

`StopDetector(stops)` with:

* `feed(chunk)` → `(text_to_emit, stopped)`. Emit everything that cannot be part of a stop string. Hold back only the
  longest suffix of the buffered text that is a **prefix** of some stop string. When a stop string appears, emit the
  text before it, set `stopped=True`, and ignore all later input (return `("", True)`).
* `flush()` → whatever is still held back (the stream ended without a stop), or `""` if stopped.

Requirements: across any chunking, the concatenation of everything emitted equals the text before the first stop
string (or the whole text). Work per call should be O(len(chunk) · max stop length), not O(total text).
Empty stop strings are ignored.
"""

class StopDetector:
    def __init__(self, stops):
        raise NotImplementedError  # TODO: implement

    def feed(self, chunk: str):
        raise NotImplementedError  # TODO: implement

    def flush(self) -> str:
        raise NotImplementedError  # TODO: implement
