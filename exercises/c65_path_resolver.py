"""
`cd` with symlinks in 3 levels (normalise → symlinks → loop detection)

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
    raise NotImplementedError  # TODO: implement
