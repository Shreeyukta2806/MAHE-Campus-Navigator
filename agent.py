"""
agent.py  –  Q-Learning Agent
==============================
Tabular Q-learning with epsilon-greedy exploration for the
10×10 MAHE campus grid.
"""

import random
import numpy as np
from grid_world import (
    ROWS, COLS, N_ACTIONS, ACTION_DELTAS,
    START_POS, GOAL_POS,
)


class QAgent:
    """
    Tabular Q-learning agent.

    Parameters
    ----------
    lr          : learning rate  α
    gamma       : discount factor  γ
    eps         : initial exploration rate  ε
    eps_min     : minimum ε (floor)
    eps_decay   : multiplicative decay per episode
    """

    def __init__(
        self,
        lr: float = 0.15,
        gamma: float = 0.92,
        eps: float = 1.0,
        eps_min: float = 0.05,
        eps_decay: float = 0.995,
    ):
        self.lr        = lr
        self.gamma     = gamma
        self.eps       = eps
        self.eps_min   = eps_min
        self.eps_decay = eps_decay

        # Q-table: shape (rows, cols, actions) – all zeros
        self.Q: np.ndarray = np.zeros((ROWS, COLS, N_ACTIONS), dtype=np.float32)

        self.episode: int      = 0
        self.rewards_hist: list = []
        self.steps_hist:   list = []

    # ── Policy ────────────────────────────────────────────────────────────────
    def act(self, state: tuple) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.eps:
            return random.randint(0, N_ACTIONS - 1)
        r, c = state
        return int(np.argmax(self.Q[r, c]))

    # ── Update ────────────────────────────────────────────────────────────────
    def update(
        self,
        state:      tuple,
        action:     int,
        reward:     float,
        next_state: tuple,
        done:       bool,
    ) -> None:
        """Bellman TD(0) update."""
        r, c   = state
        nr, nc = next_state
        old_q  = self.Q[r, c, action]
        next_q = 0.0 if done else float(np.max(self.Q[nr, nc]))
        self.Q[r, c, action] += self.lr * (reward + self.gamma * next_q - old_q)

    # ── Episode bookkeeping ───────────────────────────────────────────────────
    def end_episode(self, total_reward: float, steps: int) -> None:
        """Call once per episode to log stats and decay ε."""
        self.rewards_hist.append(total_reward)
        self.steps_hist.append(steps)
        self.eps     = max(self.eps_min, self.eps * self.eps_decay)
        self.episode += 1

    # ── Greedy path (for demo / visualisation) ─────────────────────────────
    def greedy_path(self) -> list:
        """
        Trace the fully-greedy (ε=0) path from START to GOAL.
        Returns a list of (r, c) tuples.  Stops on loop or out-of-bounds.
        """
        visited: set = set()
        pos          = START_POS
        path         = [pos]

        for _ in range(ROWS * COLS * 4):
            if pos == GOAL_POS:
                break
            r, c  = pos
            best  = int(np.argmax(self.Q[r, c]))
            dr,dc = ACTION_DELTAS[best]
            npos  = (r + dr, c + dc)

            if not (0 <= npos[0] < ROWS and 0 <= npos[1] < COLS):
                break
            if npos in visited:
                break

            visited.add(pos)
            pos = npos
            path.append(pos)

        return path
