"""
Banking system in 4 levels (accounts → top spenders → scheduled payments → merges and history)

The banking ledger is one of the most widely circulated multi-level problems from 2025–26 frontier-lab assessments.
Build it level by level; every method takes the current time `ts` and calls arrive with increasing `ts`. Amounts are
positive ints.

**Level 1 — accounts.**

* `create_account(ts, account_id)` → `True`, or `False` if it already exists.
* `deposit(ts, account_id, amount)` → new balance, or `None` if the account doesn't exist.
* `transfer(ts, source, target, amount)` → the source's new balance, or `None` if either account is missing,
  `source == target`, or the source has insufficient funds.

**Level 2 — top spenders.**

* `top_spenders(ts, n)` → up to `n` strings `"id(total)"` where total is the sum of money that has *left* the
  account (transfers out, and level-3 payments), sorted by total descending, then id ascending.

**Level 3 — scheduled payments.**

* `schedule_payment(ts, account_id, amount, delay)` → a payment id `"payment1"`, `"payment2"`, … (global counter), or
  `None` if the account doesn't exist. The payment runs at time `ts + delay`.
* `cancel_payment(ts, account_id, payment_id)` → `True` if that pending payment belongs to the account and was
  cancelled, else `False`.
* Before processing **any** call at time `ts`, run every pending payment due at or before `ts`, in order of due time,
  then creation order. A payment withdraws the money (it counts as outgoing); if funds are insufficient it is skipped.

**Level 4 — merges and history.**

* `merge_accounts(ts, keep, remove)` → `True` on success (`False` if either is missing or they're equal). `remove`'s
  balance and outgoing total are added to `keep`; its pending payments now belong to `keep` (same ids); `remove` stops
  existing (all calls on it behave as if it was never created, except `balance_at` for times before the merge).
* `balance_at(ts, account_id, time_at)` → the account's balance just after all operations at `time_at`, or `None` if
  the account didn't exist then.
"""

import bisect

import heapq

from dataclasses import dataclass, field

@dataclass
class Account:
    balance: int = 0
    outgoing: int = 0
    created: int = 0
    closed: int | None = None                                # merge time if merged away
    times: list = field(default_factory=list)                # history: times[i], balances[i]
    balances: list = field(default_factory=list)

class Bank:
    def __init__(self):
        raise NotImplementedError  # TODO: implement

    def record(self, ts, acc: Account) -> None:
        """Append (ts, balance) to the account's history, replacing an entry for the same ts."""
        raise NotImplementedError  # TODO: implement

    def process_due(self, ts) -> None:
        """Run every pending payment due at or before ts (level 3)."""
        raise NotImplementedError  # TODO: implement

    def create_account(self, ts, account_id) -> bool:
        raise NotImplementedError  # TODO: implement

    def deposit(self, ts, account_id, amount):
        raise NotImplementedError  # TODO: implement

    def transfer(self, ts, source, target, amount):
        raise NotImplementedError  # TODO: implement

    def top_spenders(self, ts, n):
        raise NotImplementedError  # TODO: implement

    def schedule_payment(self, ts, account_id, amount, delay):
        raise NotImplementedError  # TODO: implement

    def cancel_payment(self, ts, account_id, payment_id) -> bool:
        raise NotImplementedError  # TODO: implement

    def merge_accounts(self, ts, keep, remove) -> bool:
        raise NotImplementedError  # TODO: implement

    def balance_at(self, ts, account_id, time_at):
        raise NotImplementedError  # TODO: implement
