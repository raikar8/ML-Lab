"""
Versioned key–value store with O(1) snapshots, reads at a snapshot, diff and rollback

Reported in 2025–26 OpenAI coding rounds as a "snapshot / versioned store" problem that grows in parts. Implement
`SnapshotStore`:

**Part 1.** `put(key, value)`, `get(key)` (→ value or `None`), `delete(key)` (→ `True` if it existed).

**Part 2.** `snapshot()` → an int id (0, 1, 2, …). It must take **O(1)** time and memory — no copying.
`get_at(key, snap_id)` → the value the key had when that snapshot was taken (or `None`). Unknown id → `KeyError`.

**Part 3.** `diff(s1, s2)` → dict `{key: (value_at_s1, value_at_s2)}` for every key whose value differs between the
two snapshots (`None` for absent).

**Part 4.** `rollback(snap_id)` — make the current state equal to that snapshot. Existing snapshots stay valid
(snapshot ids keep increasing; rollback is itself just a set of new writes).
"""

import bisect

_MISSING = object()        # tombstone

class SnapshotStore:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def write(self, key, value) -> None:
        """Record value for key in the current version (overwriting a write in the same version)."""
        raise NotImplementedError  # TODO: implement

    def read(self, key, version):
        """Value of key as of version (inclusive), or None."""
        raise NotImplementedError  # TODO: implement

    def put(self, key, value) -> None:
        raise NotImplementedError  # TODO: implement

    def get(self, key):
        raise NotImplementedError  # TODO: implement

    def delete(self, key) -> bool:
        raise NotImplementedError  # TODO: implement

    def snapshot(self) -> int:
        raise NotImplementedError  # TODO: implement

    def get_at(self, key, snap_id):
        raise NotImplementedError  # TODO: implement

    def diff(self, s1, s2) -> dict:
        raise NotImplementedError  # TODO: implement

    def rollback(self, snap_id) -> None:
        raise NotImplementedError  # TODO: implement
