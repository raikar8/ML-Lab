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
        self.stops = [s for s in stops if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.held = ""
        self.stopped = False

    def feed(self, chunk: str):
        if self.stopped:
            return "", True
        buf = self.held + chunk
        # 1) earliest complete stop string in buf (only the held part + chunk can contain a new one)
        first = -1
        for s in self.stops:
            i = buf.find(s)
            if i != -1 and (first == -1 or i < first):
                first = i
        if first != -1:
            self.stopped, self.held = True, ""
            return buf[:first], True
        # 2) hold back the longest suffix that is a prefix of a stop string
        keep = 0
        for k in range(min(len(buf), self.max_len - 1), 0, -1):
            tail = buf[-k:]
            if any(s.startswith(tail) for s in self.stops):
                keep = k
                break
        self.held = buf[len(buf) - keep:]
        return buf[:len(buf) - keep], False

    def flush(self) -> str:
        if self.stopped:
            return ""
        out, self.held = self.held, ""
        return out
