"""
title: Expiring GPU-credit ledger (grants with expiry → earliest-expiry spending → out-of-order events)
pattern: Practical build (multi-level)
level: hard
time: 50
frequency: high
week: 22
day: 4
tags: design, multi-level, heap, event-sourcing, timestamps, replay
complexity: in-order: grant O(log g), spend O(k log g) for k grants touched; level 3 query O(e log e) replay of e events
hint: Spend from the grant that expires soonest first (it is the one you'd otherwise lose): a min-heap of [expires_at, remaining].
hint: A grant is usable at time t if granted_at <= t < expires_at. Drop expired grants from the heap top lazily.
hint: Level 3: store events, sort by (time, grants before spends, arrival order) and *replay* on query. Event sourcing turns out-of-order input into a simple, correct design.
follow-up: Replay is O(events) per query. Make it fast (periodic checkpoints of the heap; replay only from the last checkpoint before t).
follow-up: Many workers spend concurrently for one team. How do you avoid overspending? (a single writer per account, or compare-and-swap on a version)

Reported in 2025–26 OpenAI coding rounds. Users receive compute credits that expire; jobs spend them.
All amounts are positive ints.

**Level 1.** `CreditLedger` with calls in non-decreasing time order:

* `grant(t, user, amount, expires_at)` — credits usable for `t <= time < expires_at`.
* `spend(t, user, amount)` → `True` and deduct if the user's usable balance at `t` covers it (all or nothing),
  else `False`.
* `balance(t, user)` → the usable balance at time `t`.

**Level 2.** Spending must take credits from the grant that **expires soonest** first.
`expired(t, user)` → the total amount that expired unused at or before `t`.

**Level 3.** Events may now arrive **out of order** (`t` can be earlier than previous calls). `balance(t, user)` and
`expired(t, user)` must reflect every event known so far with time ≤ `t`, replayed in time order (at equal times,
grants before spends, then arrival order). A spend is accepted or rejected during that replay; the return value of
`spend` is whether it would be accepted given the events known when it arrives.
"""
import heapq


class CreditLedger:
    def __init__(self):
        self.events: dict = {}                     # user -> [(t, kind_order, seq, kind, amount, expires_at)]
        self.seq = 0

    def add(self, user, t, kind, amount, expires_at=None) -> None:
        self.seq += 1
        order = 0 if kind == "grant" else 1
        self.events.setdefault(user, []).append((t, order, self.seq, kind, amount, expires_at))

    def replay(self, user, until):
        """Replay the user's events with time <= until; return (balance, expired, accepted spend seqs)."""
        heap, expired, accepted = [], 0, set()
        for t, _, seq, kind, amount, exp in sorted(self.events.get(user, [])):
            if t > until:
                break
            while heap and heap[0][0] <= t:            # grants that expired before this event
                expired += heapq.heappop(heap)[1]
            if kind == "grant":
                if exp > t:
                    heapq.heappush(heap, [exp, amount])
            else:
                if sum(r for _, r in heap) >= amount:
                    accepted.add(seq)
                    need = amount
                    while need:
                        take = min(need, heap[0][1])
                        heap[0][1] -= take
                        need -= take
                        if heap[0][1] == 0:
                            heapq.heappop(heap)
        while heap and heap[0][0] <= until:
            expired += heapq.heappop(heap)[1]
        return sum(r for _, r in heap), expired, accepted

    def grant(self, t, user, amount, expires_at) -> None:
        self.add(user, t, "grant", amount, expires_at)

    def spend(self, t, user, amount) -> bool:
        self.add(user, t, "spend", amount)
        return self.seq in self.replay(user, t)[2]

    def balance(self, t, user) -> int:
        return self.replay(user, t)[0]

    def expired(self, t, user) -> int:
        return self.replay(user, t)[1]
