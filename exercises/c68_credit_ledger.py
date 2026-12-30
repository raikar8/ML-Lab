"""
Expiring GPU-credit ledger (grants with expiry → earliest-expiry spending → out-of-order events)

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
        raise NotImplementedError  # TODO: implement

    def add(self, user, t, kind, amount, expires_at=None) -> None:
        raise NotImplementedError  # TODO: implement

    def replay(self, user, until):
        """Replay the user's events with time <= until; return (balance, expired, accepted spend seqs)."""
        raise NotImplementedError  # TODO: implement

    def grant(self, t, user, amount, expires_at) -> None:
        raise NotImplementedError  # TODO: implement

    def spend(self, t, user, amount) -> bool:
        raise NotImplementedError  # TODO: implement

    def balance(self, t, user) -> int:
        raise NotImplementedError  # TODO: implement

    def expired(self, t, user) -> int:
        raise NotImplementedError  # TODO: implement
