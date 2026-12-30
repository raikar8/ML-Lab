"""Tiny environments with known dynamics, so every algorithm can be checked exactly.

BernoulliBandit  k arms with success probabilities p (Sutton & Barto ch. 2 style testbed, Bernoulli rewards)
GridMDP          a tabular MDP with explicit P[s][a] = [(prob, next_state, reward, done)] — the same layout as
                 Gymnasium's toy-text `env.unwrapped.P`, so DP code transfers directly
CliffWalking     the 4×12 grid from Sutton & Barto Example 6.6: −1 per step, −100 and back to start for the cliff
"""
from __future__ import annotations

import numpy as np


class BernoulliBandit:
    def __init__(self, probs, rng=None):
        self.p = np.asarray(probs, dtype=float)
        self.k = len(self.p)
        self.rng = rng or np.random.default_rng()

    def pull(self, a: int) -> float:
        return float(self.rng.random() < self.p[a])

    @property
    def best_mean(self) -> float:
        return float(self.p.max())


class GridMDP:
    """n_rows × n_cols grid, actions 0=up 1=right 2=down 3=left. Reaching `goal` gives +1 and ends; `holes` end with 0.
    With slip > 0 the agent moves in a perpendicular direction with probability slip/2 each (FrozenLake-like)."""

    MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, n_rows=4, n_cols=4, goal=None, holes=(), slip=0.0, step_reward=0.0):
        self.n_rows, self.n_cols = n_rows, n_cols
        self.nS, self.nA = n_rows * n_cols, 4
        self.goal = goal if goal is not None else self.nS - 1
        self.holes = set(holes)
        self.P = {s: {a: self._outcomes(s, a, slip, step_reward) for a in range(4)} for s in range(self.nS)}

    def _move(self, s, a):
        r, c = divmod(s, self.n_cols)
        dr, dc = self.MOVES[a]
        r2, c2 = min(max(r + dr, 0), self.n_rows - 1), min(max(c + dc, 0), self.n_cols - 1)
        return r2 * self.n_cols + c2

    def _outcomes(self, s, a, slip, step_reward):
        if s == self.goal or s in self.holes:
            return [(1.0, s, 0.0, True)]
        dirs = [(1 - slip, a)] + ([(slip / 2, (a + 1) % 4), (slip / 2, (a + 3) % 4)] if slip else [])
        out = []
        for p, d in dirs:
            s2 = self._move(s, d)
            done = s2 == self.goal or s2 in self.holes
            out.append((p, s2, (1.0 if s2 == self.goal else 0.0) + step_reward, done))
        return out


class CliffWalking:
    """Start bottom-left (row 3, col 0), goal bottom-right; the cells between them on row 3 are the cliff."""

    nS, nA = 48, 4
    start, goal = 36, 47

    def __init__(self):
        self.s = self.start

    def reset(self) -> int:
        self.s = self.start
        return self.s

    def step(self, a: int):
        r, c = divmod(self.s, 12)
        dr, dc = GridMDP.MOVES[a]
        r, c = min(max(r + dr, 0), 3), min(max(c + dc, 0), 11)
        s2 = r * 12 + c
        if r == 3 and 0 < c < 11:                       # fell off the cliff
            self.s = self.start
            return self.s, -100.0, False
        self.s = s2
        return s2, -1.0, s2 == self.goal

    @staticmethod
    def greedy_path(Q, max_steps=100) -> list[int]:
        env = CliffWalking()
        s, path = env.reset(), [CliffWalking.start]
        for _ in range(max_steps):
            s, _, done = env.step(int(np.argmax(Q[s])))
            path.append(s)
            if done:
                break
        return path
