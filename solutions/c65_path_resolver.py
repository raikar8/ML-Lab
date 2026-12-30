"""
title: `cd` with symlinks in 3 levels (normalise → symlinks → loop detection)
pattern: Practical build (multi-level)
level: medium
time: 35
frequency: high
week: 2
day: 4
tags: design, multi-level, stack, strings, graph, cycle-detection
complexity: O(L · k) for path length L and k symlink expansions (bounded by MAX_LINKS)
hint: Level 1 is a stack of components: skip "" and ".", pop on "..", push anything else. Absolute paths reset the stack.
hint: Level 2: walk components one by one; after pushing one, if the path so far is a symlink, replace the stack with the resolved target and continue with the remaining components.
hint: Level 3: count expansions; real kernels give up after 40 (ELOOP). Cheaper than tracking visited sets, and handles indirect loops.
follow-up: Why does `cd ..` after following a symlink differ between `cd -L` and `cd -P` in bash?
follow-up: Longest-prefix symlink matching on a million links: what structure? (a trie over path components)

Reported in 2025–26 OpenAI coding rounds ("implement cd, then add symlinks"). Paths use `/`; the root is `/`.

**Level 1.** `cd(cwd, path)` → the new absolute, normalised directory. `cwd` is absolute. `path` may be absolute or
relative and may contain `.`, `..` and repeated slashes. `..` at the root stays at the root. No trailing slash
(except the root itself).

**Level 2.** `cd(cwd, path, links)` — `links` maps absolute link paths (e.g. `"/a/b"`) to targets. A target is
absolute or relative to the link's parent directory, and may itself contain links. Every component reached while
walking is checked: if the path so far is a link, follow it (physical resolution, like `cd -P`).

**Level 3.** If resolution needs more than `MAX_LINKS` expansions, raise `RuntimeError("too many levels of symbolic links")`.
"""
MAX_LINKS = 40


def cd(cwd: str, path: str, links: dict | None = None) -> str:
    links = links or {}
    stack: list[str] = []
    pending = (path if path.startswith("/") else cwd + "/" + path).split("/")
    pending.reverse()                                      # pop() gives the next component
    expansions = 0
    while pending:
        part = pending.pop()
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                stack.pop()
            continue
        stack.append(part)
        here = "/" + "/".join(stack)
        if here in links:
            expansions += 1
            if expansions > MAX_LINKS:
                raise RuntimeError("too many levels of symbolic links")
            target = links[here]
            stack.pop()                                    # the link's parent directory
            if target.startswith("/"):
                stack = []
            pending.extend(reversed(target.split("/")))
    return "/" + "/".join(stack)
