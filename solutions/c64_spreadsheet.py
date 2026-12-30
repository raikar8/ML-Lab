"""
title: Spreadsheet engine in 4 levels (calculator → cell references with caching → cycles → SUM ranges)
pattern: Practical build (multi-level)
level: hard
time: 75
frequency: high
week: 23
day: 4
tags: design, multi-level, parsing, recursive-descent, graph, dfs, caching, basic-calculator
complexity: set O(d) to invalidate d dependents + O(V+E) cycle check; get O(1) when cached, else O(size of the formulas it needs)
hint: Level 1 is "Basic Calculator": tokenize, then recursive descent with one function per precedence level — expr = term (± term)*, term = factor (×/÷ factor)*, factor = number | cell | (expr) | −factor.
hint: Keep two graphs: deps[c] = cells c's formula reads; users[c] = cells that read c. set() invalidates the cached values of everything reachable through users.
hint: Cycle check before committing: the new formula for c creates a cycle iff c is reachable from one of the cells it references (DFS over deps).
follow-up: Make recalculation eager instead of lazy: recompute dependents in topological order (Kahn's algorithm) after each set.
follow-up: A real spreadsheet has 10⁶ cells and SUM(A1:A1000000). How do you avoid 10⁶ dependency edges? (range nodes / interval index)

Reported in 2025–26 OpenAI rounds (spreadsheet with dependency cycles) and, for level 1, as Meta's frequently tagged
"Basic Calculator". Cells are named like `A1`, `B12`, `AA3` (column letters, row number).

**Level 1 — calculator.** Module function `evaluate_expression(text)` evaluates an expression with numbers (ints or
decimals), `+ - * /`, parentheses, unary minus and spaces, with normal precedence; returns a float. No `eval`.

**Level 2 — cells.** `Sheet.set(cell, raw)`: `raw` is a number or a string; a string starting with `=` is a formula that
may reference cells (`=A1*2+B3`). `Sheet.get(cell)` → float (empty cells are 0). Values must be **cached**: `get` must
not re-evaluate a formula whose inputs didn't change. Count every formula evaluation in `self.evaluations`.

**Level 3 — cycles.** `set` must raise `ValueError` if the new formula would create a dependency cycle
(including `A1 = A1`), and leave the sheet unchanged.

**Level 4 — ranges.** Formulas may use `SUM(A1:B3)` (rectangular range, inclusive) anywhere a number may appear.
"""
import re

TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|([A-Z]+\d+)|(SUM)|(.))")


def tokenize(text: str) -> list:
    """Split into tokens: ('num', 2.0), ('cell', 'A1'), ('sum', 'SUM'), ('op', '+'), ..."""
    out = []
    for num, cell, sm, op in TOKEN.findall(text.strip()):
        if num:
            out.append(("num", float(num)))
        elif cell:
            out.append(("cell", cell))
        elif sm:
            out.append(("sum", sm))
        elif op.strip():
            out.append(("op", op))
    return out


def col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n


def col_name(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def cells_in_range(a: str, b: str) -> list:
    """All cell names in the rectangle with corners a and b."""
    ca, ra = re.match(r"([A-Z]+)(\d+)", a).groups()
    cb, rb = re.match(r"([A-Z]+)(\d+)", b).groups()
    c0, c1 = sorted((col_index(ca), col_index(cb)))
    r0, r1 = sorted((int(ra), int(rb)))
    return [f"{col_name(c)}{r}" for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]


def references(tokens: list) -> set:
    """Every cell a token list reads, with SUM ranges expanded."""
    refs = set()
    for i, (kind, val) in enumerate(tokens):
        if kind == "cell":
            if i + 2 < len(tokens) and tokens[i + 1] == ("op", ":") and tokens[i + 2][0] == "cell":
                refs.update(cells_in_range(val, tokens[i + 2][1]))
            else:
                refs.add(val)
    return refs


def evaluate(tokens: list, lookup) -> float:
    """Recursive descent over tokens; lookup(cell) -> float."""
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else (None, None)

    def take(expected=None):
        nonlocal pos
        tok = peek()
        if tok[0] is None or (expected is not None and tok != expected):
            raise ValueError(f"expected {expected}, got {tok}")
        pos += 1
        return tok

    def expr():
        v = term()
        while peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            v = v + term() if op == "+" else v - term()
        return v

    def term():
        v = factor()
        while peek() in (("op", "*"), ("op", "/")):
            op = take()[1]
            v = v * factor() if op == "*" else v / factor()
        return v

    def factor():
        kind, val = peek()
        if (kind, val) == ("op", "-"):
            take()
            return -factor()
        if (kind, val) == ("op", "+"):
            take()
            return factor()
        if kind == "num":
            take()
            return val
        if kind == "cell":
            take()
            return lookup(val)
        if kind == "sum":
            take(); take(("op", "("))
            a = take()[1]; take(("op", ":")); b = take()[1]
            take(("op", ")"))
            return sum(lookup(c) for c in cells_in_range(a, b))
        if (kind, val) == ("op", "("):
            take()
            v = expr()
            take(("op", ")"))
            return v
        raise ValueError(f"unexpected token {(kind, val)}")

    v = expr()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens from {tokens[pos]}")
    return v


def evaluate_expression(text: str) -> float:
    return float(evaluate(tokenize(text), lambda cell: 0.0))


class Sheet:
    def __init__(self):
        self.raw: dict = {}            # cell -> float or token list
        self.deps: dict = {}           # cell -> set of cells it reads
        self.users: dict = {}          # cell -> set of cells that read it
        self.cache: dict = {}
        self.evaluations = 0

    def reaches(self, start, goal) -> bool:
        """Is goal reachable from start by following deps?"""
        stack, seen = [start], set()
        while stack:
            c = stack.pop()
            if c == goal:
                return True
            if c not in seen:
                seen.add(c)
                stack.extend(self.deps.get(c, ()))
        return False

    def invalidate(self, cell) -> None:
        stack, seen = [cell], set()
        while stack:
            c = stack.pop()
            if c not in seen:
                seen.add(c)
                self.cache.pop(c, None)
                stack.extend(self.users.get(c, ()))

    def set(self, cell, raw) -> None:
        if isinstance(raw, str) and raw.startswith("="):
            tokens = tokenize(raw[1:])
            refs = references(tokens)
            if any(self.reaches(r, cell) for r in refs):
                raise ValueError(f"setting {cell} creates a cycle")
            value = tokens
        else:
            refs, value = set(), float(raw)
        for r in self.deps.get(cell, ()):
            self.users[r].discard(cell)
        self.deps[cell] = refs
        for r in refs:
            self.users.setdefault(r, set()).add(cell)
        self.raw[cell] = value
        self.invalidate(cell)

    def get(self, cell) -> float:
        if cell in self.cache:
            return self.cache[cell]
        value = self.raw.get(cell, 0.0)
        if isinstance(value, list):
            self.evaluations += 1
            value = float(evaluate(value, self.get))
        self.cache[cell] = value
        return value
