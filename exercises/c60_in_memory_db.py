"""
In-memory database in 4 levels (records → scans → TTL → backup/restore)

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
        raise NotImplementedError  # TODO: implement

    def alive(self, ts, key, field):
        """Return (value, expires_at) if the field exists and is alive at ts, else None."""
        raise NotImplementedError  # TODO: implement

    def set(self, ts, key, field, value) -> None:
        raise NotImplementedError  # TODO: implement

    def get(self, ts, key, field):
        raise NotImplementedError  # TODO: implement

    def delete(self, ts, key, field) -> bool:
        raise NotImplementedError  # TODO: implement

    def scan(self, ts, key):
        raise NotImplementedError  # TODO: implement

    def scan_prefix(self, ts, key, prefix):
        raise NotImplementedError  # TODO: implement

    def set_with_ttl(self, ts, key, field, value, ttl) -> None:
        raise NotImplementedError  # TODO: implement

    def backup(self, ts) -> int:
        raise NotImplementedError  # TODO: implement

    def restore(self, ts, ts_to_restore) -> None:
        raise NotImplementedError  # TODO: implement
