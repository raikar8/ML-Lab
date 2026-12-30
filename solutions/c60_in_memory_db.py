"""
title: In-memory database in 4 levels (records → scans → TTL → backup/restore)
pattern: Practical build (multi-level)
level: hard
time: 90
frequency: very high
week: 20
day: 2
tags: design, multi-level, timestamps, ttl, snapshots, codesignal-style
complexity: set/get/delete O(1); scan O(f log f) for f fields of a key; backup O(total fields); restore O(fields in the backup)
hint: Store `records[key][field] = (value, expires_at)` with `expires_at = None` for no TTL. One helper answers "is this alive at ts?" and every level reuses it.
hint: Level 3 changes every earlier method: reads must skip expired fields. Code levels 1–2 so the "alive" test is in one place, and level 3 becomes a small change.
hint: Level 4: a backup stores each live field with its *remaining* TTL (expires_at − ts). Restoring at time t re-anchors it as t + remaining.
follow-up: The interviewer adds level 5: "compare-and-set(ts, key, field, expected, new)". Where does it go, and how do you keep it atomic if two threads call it?
follow-up: How would you persist this to disk with crash safety? (append-only log + periodic snapshot, i.e. what level 4 already models)
follow-up: Make scans fast for a million fields per key (keep fields in a sorted structure; prefix scan = bisect range).

Reported in 2025–26 as the most common format of frontier-lab online assessments (e.g. Anthropic's 90-minute
CodeSignal test): **one problem that grows over four levels**, each unlocking only after the previous one passes. You are
graded on finishing every level and on code that survives the next level without a rewrite. Build it level by level
and run the tests after each.

Implement `InMemoryDB`. Every method takes the current time `ts` (an int; calls arrive with non-decreasing `ts`).

**Level 1 — records.** A record is a key with named fields.

* `set(ts, key, field, value)` — store the value (overwrite if present).
* `get(ts, key, field)` — the value, or `None`.
* `delete(ts, key, field)` — remove the field; return `True` if it existed, else `False`. A key with no fields left
  disappears.

**Level 2 — scans.**

* `scan(ts, key)` — list of `(field, value)` for that key, sorted by field name; `[]` if the key doesn't exist.
* `scan_prefix(ts, key, prefix)` — the same, only fields that start with `prefix`.

**Level 3 — TTL.**

* `set_with_ttl(ts, key, field, value, ttl)` — like `set`, but the field is alive only for `ts <= now < ts + ttl`.
  A later plain `set` of the same field removes its TTL.
* Every earlier method must treat expired fields as absent (`get` returns `None`, `delete` returns `False`, scans skip them).

**Level 4 — backup and restore.**

* `backup(ts)` — save the state of all *live* fields, remembering each field's **remaining** TTL; return the number of
  keys that have at least one live field.
* `restore(ts, ts_to_restore)` — replace the whole database with the latest backup taken at or before `ts_to_restore`
  (raise `ValueError` if there is none). A restored field with remaining TTL `r` expires at `ts + r`.
"""


class InMemoryDB:
    def __init__(self):
        self.records: dict[str, dict[str, tuple[object, int | None]]] = {}
        self.backups: list[tuple[int, dict]] = []          # (backup ts, {key: {field: (value, remaining or None)}})

    # ---- one place that knows about expiry (levels 1-3 all go through it) ----
    def alive(self, ts, key, field):
        """Return (value, expires_at) if the field exists and is alive at ts, else None."""
        entry = self.records.get(key, {}).get(field)
        if entry is None:
            return None
        value, expires = entry
        if expires is not None and ts >= expires:
            return None
        return entry

    # ---- level 1 ----
    def set(self, ts, key, field, value) -> None:
        self.records.setdefault(key, {})[field] = (value, None)

    def get(self, ts, key, field):
        entry = self.alive(ts, key, field)
        return None if entry is None else entry[0]

    def delete(self, ts, key, field) -> bool:
        if self.alive(ts, key, field) is None:
            return False
        fields = self.records[key]
        del fields[field]
        if not fields:
            del self.records[key]
        return True

    # ---- level 2 ----
    def scan(self, ts, key):
        return self.scan_prefix(ts, key, "")

    def scan_prefix(self, ts, key, prefix):
        out = []
        for field in sorted(self.records.get(key, {})):
            if field.startswith(prefix):
                entry = self.alive(ts, key, field)
                if entry is not None:
                    out.append((field, entry[0]))
        return out

    # ---- level 3 ----
    def set_with_ttl(self, ts, key, field, value, ttl) -> None:
        self.records.setdefault(key, {})[field] = (value, ts + ttl)

    # ---- level 4 ----
    def backup(self, ts) -> int:
        snap: dict = {}
        for key, fields in self.records.items():
            for field in fields:
                entry = self.alive(ts, key, field)
                if entry is not None:
                    value, expires = entry
                    snap.setdefault(key, {})[field] = (value, None if expires is None else expires - ts)
        self.backups.append((ts, snap))
        return len(snap)

    def restore(self, ts, ts_to_restore) -> None:
        chosen = None
        for bts, snap in self.backups:                     # backups are in time order
            if bts <= ts_to_restore:
                chosen = snap
        if chosen is None:
            raise ValueError(f"no backup at or before {ts_to_restore}")
        self.records = {
            key: {f: (v, None if r is None else ts + r) for f, (v, r) in fields.items()}
            for key, fields in chosen.items()
        }
