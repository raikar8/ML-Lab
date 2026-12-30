"""
title: Banking system in 4 levels (accounts → top spenders → scheduled payments → merges and history)
pattern: Practical build (multi-level)
level: hard
time: 90
frequency: very high
week: 21
day: 2
tags: design, multi-level, timestamps, heap, event-processing, codesignal-style
complexity: deposit/transfer O(1) + due payments; top_spenders O(a log a); balance_at O(log h) by bisect over an account's history
hint: Keep one `Account` record (balance, outgoing total, history list of (ts, balance)). Every level adds fields, not new data stores.
hint: Level 3: before *any* operation at time ts, run every scheduled payment due at or before ts, in (due time, creation order). A heap keyed by (due, sequence) does it.
hint: Level 4: history is a list of (ts, balance) appended after every change, so balance_at is a bisect. A merged-away account keeps its history for times before the merge.
follow-up: Two requests hit transfer() at the same time on different threads. What breaks and how do you lock (per-account locks in a fixed order to avoid deadlock)?
follow-up: Real ledgers never store a mutable balance as the source of truth. What do they store instead? (immutable double-entry journal; balance = sum of entries)
follow-up: How would you make scheduled payments survive a restart? (persist the heap as rows with status; idempotent execution keyed by payment id)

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
        self.accounts: dict[str, Account] = {}               # live accounts
        self.archive: dict[str, list[Account]] = {}          # every account ever created under an id
        self.pending: list = []                              # heap of (due, seq, payment_id)
        self.payments: dict[str, list] = {}                  # payment_id -> [owner, amount]
        self.seq = 0

    def record(self, ts, acc: Account) -> None:
        """Append (ts, balance) to the account's history, replacing an entry for the same ts."""
        if acc.times and acc.times[-1] == ts:
            acc.balances[-1] = acc.balance
        else:
            acc.times.append(ts)
            acc.balances.append(acc.balance)

    def process_due(self, ts) -> None:
        """Run every pending payment due at or before ts (level 3)."""
        while self.pending and self.pending[0][0] <= ts:
            due, _, pid = heapq.heappop(self.pending)
            if pid not in self.payments:                     # cancelled
                continue
            owner, amount = self.payments.pop(pid)
            acc = self.accounts.get(owner)
            if acc is not None and acc.balance >= amount:
                acc.balance -= amount
                acc.outgoing += amount
                self.record(due, acc)

    # ---- level 1 ----
    def create_account(self, ts, account_id) -> bool:
        self.process_due(ts)
        if account_id in self.accounts:
            return False
        acc = Account(created=ts)
        self.accounts[account_id] = acc
        self.archive.setdefault(account_id, []).append(acc)
        self.record(ts, acc)
        return True

    def deposit(self, ts, account_id, amount):
        self.process_due(ts)
        acc = self.accounts.get(account_id)
        if acc is None:
            return None
        acc.balance += amount
        self.record(ts, acc)
        return acc.balance

    def transfer(self, ts, source, target, amount):
        self.process_due(ts)
        a, b = self.accounts.get(source), self.accounts.get(target)
        if a is None or b is None or source == target or a.balance < amount:
            return None
        a.balance -= amount
        a.outgoing += amount
        b.balance += amount
        self.record(ts, a)
        self.record(ts, b)
        return a.balance

    # ---- level 2 ----
    def top_spenders(self, ts, n):
        self.process_due(ts)
        ranked = sorted(self.accounts.items(), key=lambda kv: (-kv[1].outgoing, kv[0]))
        return [f"{aid}({acc.outgoing})" for aid, acc in ranked[:n]]

    # ---- level 3 ----
    def schedule_payment(self, ts, account_id, amount, delay):
        self.process_due(ts)
        if account_id not in self.accounts:
            return None
        self.seq += 1
        pid = f"payment{self.seq}"
        self.payments[pid] = [account_id, amount]
        heapq.heappush(self.pending, (ts + delay, self.seq, pid))
        return pid

    def cancel_payment(self, ts, account_id, payment_id) -> bool:
        self.process_due(ts)
        p = self.payments.get(payment_id)
        if p is None or p[0] != account_id or account_id not in self.accounts:
            return False
        del self.payments[payment_id]
        return True

    # ---- level 4 ----
    def merge_accounts(self, ts, keep, remove) -> bool:
        self.process_due(ts)
        a, b = self.accounts.get(keep), self.accounts.get(remove)
        if a is None or b is None or keep == remove:
            return False
        a.balance += b.balance
        a.outgoing += b.outgoing
        for p in self.payments.values():
            if p[0] == remove:
                p[0] = keep
        b.closed = ts
        del self.accounts[remove]
        self.record(ts, a)
        return True

    def balance_at(self, ts, account_id, time_at):
        self.process_due(ts)
        for acc in reversed(self.archive.get(account_id, [])):
            if acc.created <= time_at and (acc.closed is None or time_at < acc.closed):
                i = bisect.bisect_right(acc.times, time_at) - 1
                return acc.balances[i]
        return None
