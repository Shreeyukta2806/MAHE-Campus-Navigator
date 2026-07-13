"""
grid_world.py  –  MAHE Bengaluru Campus Environment
====================================================
Defines the 10×10 campus grid, zone layout, random obstacle placement,
and the environment step function consumed by the Q-learning agent.

Cell types:
  ROAD (0)      – grey road / open space  → navigable
  BUILDING (1)  – named campus zone        → navigable
  OBSTACLE (2)  – stray dog / crowd / cone → blocked
  GOAL (3)      – Gate 1 (destination)     → episode end  +100
  START (4)     – Gate 3 (origin)          → always navigable
"""

import numpy as np
import random

# ── Grid size ──────────────────────────────────────────────────────────────────
ROWS, COLS = 10, 10

# ── Cell type constants ────────────────────────────────────────────────────────
ROAD, BUILDING, OBSTACLE, GOAL, START = 0, 1, 2, 3, 4

# ── Actions  0=Up  1=Down  2=Left  3=Right ────────────────────────────────────
N_ACTIONS     = 4
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES  = ["Up", "Down", "Left", "Right"]

# ── Fixed terminals ────────────────────────────────────────────────────────────
START_POS = (9, 0)   # Gate 3  (bottom-left)
GOAL_POS  = (0, 9)   # Gate 1  (top-right)

# ── Campus zone map  (row, col) → (display_label, cell_type) ──────────────────
CAMPUS: dict = {
    # Gates
    (0, 9): ("GATE 1",     GOAL),
    (9, 0): ("GATE 3",     START),
    (9, 9): ("GATE 2",     ROAD),

    # Top-left  – Science Labs
    (1, 0): ("BIO LAB",    BUILDING),
    (2, 0): ("CHEM LAB",   BUILDING),
    (1, 1): ("PHYS LAB",   BUILDING),
    (2, 1): ("CS LAB",     BUILDING),

    # Top-right – Medical block
    (1, 8): ("MED CTR",    BUILDING),
    (2, 8): ("CLINIC",     BUILDING),
    (1, 9): ("PHARMACY",   BUILDING),
    (2, 9): ("COUNSEL",    BUILDING),

    # Mid-left  – Admin
    (4, 0): ("ADMIN",      BUILDING),
    (5, 0): ("PRINCIPAL",  BUILDING),
    (4, 1): ("FINANCE",    BUILDING),
    (5, 1): ("EXAM CELL",  BUILDING),

    # Centre    – Open spaces
    (4, 4): ("OPEN AUDI",  BUILDING),
    (4, 5): ("EVENTS GND", BUILDING),
    (5, 4): ("MIT SQ",     BUILDING),
    (5, 5): ("FOUNTAIN",   BUILDING),

    # Mid-right – MARC
    (4, 8): ("MARC",       BUILDING),
    (5, 8): ("M-AUDI",     BUILDING),
    (4, 9): ("RESEARCH",   BUILDING),
    (5, 9): ("MIT DEPT",   BUILDING),

    # Bot-left  – Library
    (7, 0): ("LIBRARY",    BUILDING),
    (8, 0): ("E-LIBRARY",  BUILDING),
    (7, 1): ("READING RM", BUILDING),
    (8, 1): ("SEMINAR",    BUILDING),

    # Bot-centre – Cafeteria
    (7, 4): ("CAFE",       BUILDING),
    (8, 4): ("FOOD COURT", BUILDING),
    (7, 5): ("CANTEEN",    BUILDING),
    (8, 5): ("JUICE BAR",  BUILDING),

    # Bot-right – Sports
    (7, 8): ("SPORTS",     BUILDING),
    (8, 8): ("TRACK",      BUILDING),
    (7, 9): ("BBALL CT",   BUILDING),
    (8, 9): ("GROUND",     BUILDING),
}

# ── Obstacle config ────────────────────────────────────────────────────────────
NUM_OBSTACLES = 14
_OBS_POOL     = ["DOG", "CROWD", "FENCE", "CONE"] * 4   # 16 labels, use first 14

# Protect a ±2 buffer around start & goal: no obstacles can spawn there
_PROTECTED: set = set()
for _p in (START_POS, GOAL_POS):
    for _dr in range(-2, 3):
        for _dc in range(-2, 3):
            _r, _c = _p[0] + _dr, _p[1] + _dc
            if 0 <= _r < ROWS and 0 <= _c < COLS:
                _PROTECTED.add((_r, _c))


# ── CampusGrid ─────────────────────────────────────────────────────────────────
class CampusGrid:
    """
    MAHE campus environment.

    Attributes
    ----------
    state_map  : ndarray (ROWS, COLS)  – integer cell types
    labels     : dict (r,c) → str     – named zone labels
    obs_labels : dict (r,c) → str     – obstacle display labels
    """

    def __init__(self, seed: int = 42):
        self.state_map  = np.zeros((ROWS, COLS), dtype=int)
        self.labels:     dict = {}
        self.obs_labels: dict = {}
        self._build(seed)

    # ── Build ──────────────────────────────────────────────────────────────────
    def _build(self, seed: int) -> None:
        rng = random.Random(seed)

        # Stamp campus zones onto the map
        for (r, c), (lbl, ct) in CAMPUS.items():
            self.state_map[r, c] = ct
            self.labels[(r, c)]  = lbl

        # Scatter obstacles over unprotected ROAD cells only
        road_cells = [
            (r, c)
            for r in range(ROWS) for c in range(COLS)
            if self.state_map[r, c] == ROAD and (r, c) not in _PROTECTED
        ]
        rng.shuffle(road_cells)
        for i, (r, c) in enumerate(road_cells[:NUM_OBSTACLES]):
            self.state_map[r, c] = OBSTACLE
            self.obs_labels[(r, c)] = _OBS_POOL[i]

        # Guarantee terminals (overwrite any accidental damage)
        self.state_map[START_POS] = START
        self.state_map[GOAL_POS]  = GOAL

    # ── Step function ──────────────────────────────────────────────────────────
    def step(self, r: int, c: int, action: int):
        """
        Execute *action* from cell (r, c).

        Returns (new_r, new_c, reward, done).

        Collision policy: if blocked (obstacle / wall) the agent stays in
        place and receives a penalty – the Q-table quickly learns to avoid it.
        """
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc

        # Wall check
        if not (0 <= nr < ROWS and 0 <= nc < COLS):
            return r, c, -2.0, False

        ct = self.state_map[nr, nc]
        if ct == OBSTACLE:
            return r, c, -10.0, False   # Stay, heavy penalty
        if ct == GOAL:
            return nr, nc, +100.0, True # Reached Gate 1!
        return nr, nc, -1.0, False      # Normal move: step cost
    