"""
title: Sampling profiler → start/end trace events (then noise filtering, then self-time)
pattern: Practical build (multi-level)
level: medium
time: 40
frequency: high
week: 15
day: 4
tags: design, multi-level, stack, diff, tracing, profiling
complexity: O(total stack depth over all samples) for levels 1 and 3; level 2 O(samples × depth) with run-length checks
hint: Compare each stack with the previous one. Find the length of the common prefix (same name at the same depth); everything below it ended (emit ends innermost-first), everything after it started (outermost-first).
hint: A frame is identified by its position and everything above it, so recursion (f → f) is just two frames at different depths.
hint: At the end, close every open frame at the last sample's time.
follow-up: How does this become a flame graph? (fold identical stacks; width = sample count)
follow-up: Why do sampling profilers miss short functions, and what does instrumentation cost instead?

Reported in 2025–26 Anthropic live-coding rounds. A sampling profiler records `samples`: a list of `(time, stack)`
in increasing time order, where `stack` is a list of function names from the outermost call to the innermost.

**Level 1.** `trace_events(samples)` → a list of `("start", time, name)` / `("end", time, name)` events. A function
starts at the first sample where its frame appears, and ends at the first sample where it no longer appears (or at
the last sample's time if it is still running then). Within one time, ends come before starts; ends are innermost
first, starts outermost first. A frame is "the same" only if every frame above it is the same too.

**Level 2.** `trace_events(samples, min_samples=k)` — ignore frames that appear in fewer than `k` consecutive samples
(sampling noise). Treat a filtered frame as absent; frames below a filtered frame are filtered as well.

**Level 3.** `self_time(samples)` → `{name: total time}` where each interval between consecutive samples is charged
to the innermost function of the earlier sample (no charge after the last sample).
"""


def common_prefix(a: list, b: list) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def filter_noise(samples: list, k: int) -> list:
    """Truncate each stack at the first frame whose run of identical prefixes is shorter than k samples."""
    if k <= 1:
        return [(t, list(s)) for t, s in samples]
    stacks = [s for _, s in samples]
    out = []
    for i, (t, s) in enumerate(samples):
        keep = 0
        for d in range(len(s)):
            prefix = s[: d + 1]
            lo = i
            while lo > 0 and stacks[lo - 1][: d + 1] == prefix:
                lo -= 1
            hi = i
            while hi + 1 < len(stacks) and stacks[hi + 1][: d + 1] == prefix:
                hi += 1
            if hi - lo + 1 < k:
                break
            keep = d + 1
        out.append((t, list(s[:keep])))
    return out


def trace_events(samples: list, min_samples: int = 1) -> list:
    samples = filter_noise(samples, min_samples)
    events, prev = [], []
    for t, stack in samples:
        n = common_prefix(prev, stack)
        for name in reversed(prev[n:]):
            events.append(("end", t, name))
        for name in stack[n:]:
            events.append(("start", t, name))
        prev = stack
    if samples:
        t_last = samples[-1][0]
        for name in reversed(prev):
            events.append(("end", t_last, name))
    return events


def self_time(samples: list) -> dict:
    out: dict = {}
    for (t0, s0), (t1, _) in zip(samples, samples[1:]):
        if s0:
            out[s0[-1]] = out.get(s0[-1], 0) + (t1 - t0)
    return out
