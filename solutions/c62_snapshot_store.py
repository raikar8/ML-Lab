"""
title: Versioned key–value store with O(1) snapshots, reads at a snapshot, diff and rollback
pattern: Practical build (multi-level)
level: medium
time: 45
frequency: very high
week: 22
day: 2
tags: design, multi-level, versioning, binary-search, copy-on-write
complexity: put/delete O(1) amortised; snapshot O(1); get_at O(log v) for v versions of a key; diff O(changed keys · log v)
hint: Never copy the dict on snapshot. Give every write the current version number and keep, per key, a list of (version, value) — a tombstone for deletes.
hint: get_at(key, s) = last entry with version ≤ s → bisect. snapshot() just returns the current version and increments it.
hint: rollback(s) writes, as new versions, the snapshot-s value of every key changed after s. Keep `changed_since[version]` sets, or check each key's last version.
follow-up: How do Git, ZFS and LSM-tree databases make snapshots cheap? (immutable data + pointers; copy-on-write)
follow-up: Memory grows forever. Add `release(snapshot_id)` and garbage-collect versions no live snapshot can see.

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
        self.version = 0                                   # writes go into this version; snapshot() seals it
        self.versions: dict = {}                           # key -> [version, ...] (non-decreasing)
        self.values: dict = {}                             # key -> [value or _MISSING, ...]

    def write(self, key, value) -> None:
        """Record value for key in the current version (overwriting a write in the same version)."""
        vs, xs = self.versions.setdefault(key, []), self.values.setdefault(key, [])
        if vs and vs[-1] == self.version:
            xs[-1] = value
        else:
            vs.append(self.version)
            xs.append(value)

    def read(self, key, version):
        """Value of key as of version (inclusive), or None."""
        vs = self.versions.get(key)
        if not vs:
            return None
        i = bisect.bisect_right(vs, version) - 1
        if i < 0:
            return None
        x = self.values[key][i]
        return None if x is _MISSING else x

    # ---- part 1 ----
    def put(self, key, value) -> None:
        self.write(key, value)

    def get(self, key):
        return self.read(key, self.version)

    def delete(self, key) -> bool:
        if self.get(key) is None:
            return False
        self.write(key, _MISSING)
        return True

    # ---- part 2 ----
    def snapshot(self) -> int:
        sid = self.version
        self.version += 1
        return sid

    def get_at(self, key, snap_id):
        if not 0 <= snap_id < self.version:
            raise KeyError(snap_id)
        return self.read(key, snap_id)

    # ---- part 3 ----
    def diff(self, s1, s2) -> dict:
        for s in (s1, s2):
            if not 0 <= s < self.version:
                raise KeyError(s)
        lo, hi = min(s1, s2), max(s1, s2)
        out = {}
        for key, vs in self.versions.items():
            # only keys written in (lo, hi] can differ
            j = bisect.bisect_right(vs, lo)
            if j < len(vs) and vs[j] <= hi:
                a, b = self.read(key, s1), self.read(key, s2)
                if a != b:
                    out[key] = (a, b)
        return out

    # ---- part 4 ----
    def rollback(self, snap_id) -> None:
        if not 0 <= snap_id < self.version:
            raise KeyError(snap_id)
        for key, vs in self.versions.items():
            if vs[-1] > snap_id:
                old = self.read(key, snap_id)
                if old != self.get(key):
                    self.write(key, _MISSING if old is None else old)
