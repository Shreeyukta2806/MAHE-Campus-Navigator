#!/usr/bin/env python3
"""
main.py  –  MAHE Bengaluru Campus Navigator
============================================
Trains a Q-learning agent to drive the MAHE-AV (with Honey on board)
from Gate 3  (bottom-left, row 9 col 0)  to  Gate 1  (top-right, row 0 col 9).
OpenCV segments the rendered grid every N ticks to show what the CV
pipeline "sees" — green = road, blue = building, red = obstacle, gold = goal.

Controls
--------
  SPACE   toggle Q-value heatmap overlay on the grid
  V       toggle training speed  (fast <-> slow)
  R       reset everything with a new random obstacle seed
  ESC     quit
"""

import sys, math, random
import pygame
import numpy as np
import cv2

from grid_world import (
    CampusGrid, ROWS, COLS,
    ROAD, BUILDING, OBSTACLE, GOAL, START,
    START_POS, GOAL_POS, ACTION_DELTAS,
)
from agent       import QAgent
from cv_observer import CVObserver

# ── Window ────────────────────────────────────────────────────────────────────
CELL    = 60           # px per grid cell
GRID_W  = COLS * CELL  # 600
GRID_H  = ROWS * CELL  # 600
PANEL_W = 440
WIN_H   = 760          # taller than grid so the full panel fits
WIN_W   = GRID_W + PANEL_W   # 1040

FPS = 30

# ── Training schedule ─────────────────────────────────────────────────────────
TRAIN_EPISODES    = 350
FAST_STEPS_PER_FR = 40
DEMO_DELAY_FRAMES = 8

# ── Colours ───────────────────────────────────────────────────────────────────
# Grid cell colours MUST match cv_observer.py RENDER_RGB
COL = {
    ROAD:      ( 85, 170,  85),
    BUILDING:  ( 70, 100, 160),
    OBSTACLE:  (200,  50,  50),
    GOAL:      (255, 195,  30),
    START:     (255, 130,   0),
    "agent":   (240, 240, 240),
    "grid_ln": ( 22,  28,  36),
    "panel":   ( 12,  16,  26),
    "strip":   ( 18,  22,  34),   # bottom strip below grid
    "text":    (228, 240, 255),   # bright white-blue
    "subtext": (155, 175, 205),   # secondary labels
    "gold":    (255, 192,  32),
    "cyan":    (  0, 215, 205),
    "green":   ( 80, 225,  80),
    "honey":   (210, 175,  95),
    "dim":     ( 65,  78, 105),
    "red":     (235,  70,  70),
}

ARROWS = {0: "\u2191", 1: "\u2193", 2: "\u2190", 3: "\u2192"}

# Remap obstacle labels to campus-relevant names
OBS_REMAP = {
    "DOG":   "DOG",
    "CROWD": "STUDENT",
    "FENCE": "DOG",
    "CONE":  "STUDENT",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def lerp_col(c1, c2, t):
    return tuple(int(a + (b - a) * clamp(t, 0, 1)) for a, b in zip(c1, c2))

def make_font(sz, bold=False):
    nm = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
    return pygame.font.SysFont(nm, sz, bold)


# ── Renderer ──────────────────────────────────────────────────────────────────
class Renderer:
    def __init__(self, screen: pygame.Surface):
        self.sc = screen
        self.ft = {
            "xs":  make_font(9),
            "sm":  make_font(11),
            "md":  make_font(13),
            "mdb": make_font(13, True),
            "lg":  make_font(17, True),
            "xl":  make_font(22, True),
        }
        self.anim: float = 0.0
        self.trail: list = []
        self.best_path: list = []

    # ── Grid ─────────────────────────────────────────────────────────────────
    def draw_grid(self, env, agent, agent_pos, show_heatmap, ep_steps, mode):
        sc = self.sc

        for r in range(ROWS):
            for c in range(COLS):
                x, y = c * CELL, r * CELL
                pos  = (r, c)
                ct   = env.state_map[r, c]
                base = COL[ct]

                if pos in self.trail:
                    ti   = self.trail.index(pos)
                    t    = ti / max(len(self.trail), 1)
                    base = lerp_col((100, 235, 100), base, t)

                if pos in self.best_path and pos != agent_pos:
                    base = lerp_col(base, (160, 245, 160), 0.48)

                pygame.draw.rect(sc, base, (x, y, CELL, CELL))

                # Q heatmap overlay
                if show_heatmap and ct != OBSTACLE:
                    maxq  = float(np.max(agent.Q[r, c]))
                    q_lo  = float(np.min(agent.Q))
                    q_rng = float(np.max(agent.Q) - q_lo + 1e-6)
                    heat  = int(clamp((maxq - q_lo) / q_rng, 0, 1) * 165)
                    hs    = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
                    pygame.draw.rect(hs, (255, 80, 30, heat), (0, 0, CELL, CELL))
                    sc.blit(hs, (x, y))

                pygame.draw.rect(sc, COL["grid_ln"], (x, y, CELL, CELL), 1)

                # Zone labels – brighter on dark cells, dark on light cells
                if pos in env.labels:
                    lbl_col = (235, 245, 255) if ct == BUILDING else (20, 30, 20)
                    for li, w in enumerate(env.labels[pos].split()[:2]):
                        ts = self.ft["xs"].render(w, True, lbl_col)
                        sc.blit(ts, (x + 3, y + 3 + li * 10))

                # Obstacle icon
                if ct == OBSTACLE and pos != agent_pos:
                    raw = env.obs_labels.get(pos, "DOG")
                    lbl = OBS_REMAP.get(raw, raw)
                    self._draw_obs(x + CELL//2, y + CELL//2, lbl)

        # Best-path green arrows
        for i in range(len(self.best_path) - 1):
            r1, c1 = self.best_path[i]
            r2, c2 = self.best_path[i + 1]
            sx, sy = c1*CELL + CELL//2, r1*CELL + CELL//2
            ex, ey = c2*CELL + CELL//2, r2*CELL + CELL//2
            pygame.draw.line(sc, COL["green"], (sx, sy), (ex, ey), 3)
            ang = math.atan2(ey - sy, ex - sx)
            for da in (-0.5, 0.5):
                hx = ex - int(9 * math.cos(ang + da))
                hy = ey - int(9 * math.sin(ang + da))
                pygame.draw.line(sc, COL["green"], (ex, ey), (hx, hy), 3)

        self._draw_agent(agent_pos)

        # ── Bottom strip (below grid, y=600 to y=760) ────────────────────────
        pygame.draw.rect(sc, COL["strip"], (0, GRID_H, GRID_W, WIN_H - GRID_H))
        pygame.draw.line(sc, (45, 58, 88), (0, GRID_H), (GRID_W, GRID_H), 2)

        # Live stats in bottom strip
        mode_str  = "TRAINING" if mode == "train" else "DEMO — following learned path"
        m_col     = (255, 175, 50) if mode == "train" else (80, 230, 80)
        step_str  = f"Step: {ep_steps}"
        path_str  = (f"Learned path: {len(self.best_path)} steps to Gate 1"
                     if self.best_path else "")

        sc.blit(self.ft["mdb"].render(mode_str,  True, m_col),     (10, GRID_H + 8))
        sc.blit(self.ft["md"].render(step_str,   True, COL["text"]), (10, GRID_H + 30))
        if path_str:
            sc.blit(self.ft["md"].render(path_str, True, COL["cyan"]), (10, GRID_H + 50))
        ctrl = "SPACE: Q-heatmap   V: speed   R: reset   ESC: quit"
        sc.blit(self.ft["sm"].render(ctrl, True, COL["dim"]),
                (GRID_W - self.ft["sm"].size(ctrl)[0] - 10, GRID_H + 140))

    def _draw_obs(self, cx, cy, label):
        bob = int(math.sin(self.anim * 2.8) * 2)
        if label == "DOG":
            # dog silhouette
            pygame.draw.ellipse(self.sc, (240,240,240), (cx-14, cy-6+bob, 28, 13))
            pygame.draw.circle(self.sc, (240,240,240), (cx+12, cy-12+bob), 7)
            pygame.draw.ellipse(self.sc, (220,220,220), (cx+15, cy-20+bob, 5, 10))
            pygame.draw.circle(self.sc, (28,28,28), (cx+13, cy-13+bob), 2)
            # tail wag
            tw = int(math.sin(self.anim*3)*4)
            pygame.draw.line(self.sc, (240,240,240),
                             (cx-14, cy-6+bob), (cx-22, cy-14+bob+tw), 3)
        else:  # STUDENT
            # stick figure
            pygame.draw.circle(self.sc, (240,240,240), (cx, cy-14+bob), 6)
            pygame.draw.line(self.sc, (240,240,240), (cx, cy-8+bob), (cx, cy+4+bob), 3)
            arm_sw = int(math.sin(self.anim*3)*3)
            pygame.draw.line(self.sc, (240,240,240),
                             (cx, cy-4+bob), (cx-9, cy+2+bob+arm_sw), 2)
            pygame.draw.line(self.sc, (240,240,240),
                             (cx, cy-4+bob), (cx+9, cy+2+bob-arm_sw), 2)
            pygame.draw.line(self.sc, (240,240,240),
                             (cx, cy+4+bob), (cx-6, cy+13+bob), 2)
            pygame.draw.line(self.sc, (240,240,240),
                             (cx, cy+4+bob), (cx+6, cy+13+bob), 2)
        ts = self.ft["xs"].render(label, True, (255, 100, 100))
        self.sc.blit(ts, (cx - ts.get_width()//2, cy + 16))

    def _draw_agent(self, pos):
        r, c = pos
        cx   = c * CELL + CELL//2
        cy   = r * CELL + CELL//2 + int(math.sin(self.anim * 3) * 2)

        # White bounding box for OpenCV detection
        pygame.draw.rect(self.sc, COL["agent"],
                         (cx-22, cy-18, 44, 36), border_radius=5)
        # Vehicle body
        VW, VH = 38, 22
        pygame.draw.rect(self.sc, (255,138,0),
                         (cx-VW//2, cy-VH//2, VW, VH), border_radius=6)
        pygame.draw.rect(self.sc, (215,98,0),
                         (cx-VW//2, cy-VH//2, VW, VH), 2, border_radius=6)
        # Cabin
        pygame.draw.rect(self.sc, (255,242,198),
                         (cx-12, cy-VH//2-11, 24, 13), border_radius=4)
        pygame.draw.rect(self.sc, (128,192,245),
                         (cx-10, cy-VH//2-10, 20, 11), border_radius=3)
        # Wheels
        for wx in (cx-13, cx+13):
            pygame.draw.circle(self.sc, (28,30,40),    (wx, cy+VH//2-1), 6)
            pygame.draw.circle(self.sc, (155,158,170), (wx, cy+VH//2-1), 3)
        # Honey dot
        pygame.draw.circle(self.sc, COL["honey"], (cx+20, cy-15), 5)
        ht = self.ft["xs"].render("H", True, (55,38,12))
        self.sc.blit(ht, (cx+17, cy-19))

    # ── Panel ─────────────────────────────────────────────────────────────────
    def draw_panel(self, env, agent, agent_pos, mode,
                   cv_masks, cv_stats, show_heatmap, episode):
        sc = self.sc
        px = GRID_W
        ft = self.ft

        pygame.draw.rect(sc, COL["panel"], (px, 0, PANEL_W, WIN_H))
        pygame.draw.line(sc, (45, 58, 90), (px, 0), (px, WIN_H), 2)

        y = 8

        def section_header(title):
            """Bold white title with a left gold accent bar."""
            nonlocal y
            pygame.draw.rect(sc, COL["gold"], (px+8, y+2, 3, 14))
            ts = ft["mdb"].render(title, True, (255, 255, 255))
            sc.blit(ts, (px+15, y))
            y += ts.get_height() + 5

        def txt(s, fk, col, indent=10):
            nonlocal y
            ts = ft[fk].render(s, True, col)
            sc.blit(ts, (px+indent, y))
            y += ts.get_height() + 2

        def hline():
            nonlocal y
            pygame.draw.line(sc, (35,48,75),
                             (px+8, y+2), (px+PANEL_W-8, y+2), 1)
            y += 7

        # ── Title ─────────────────────────────────────────────────────────────
        sc.blit(ft["xl"].render("MAHE Campus Navigator", True, COL["gold"]),
                (px+10, y)); y += 29
        sc.blit(ft["md"].render("Q-Learning + OpenCV  |  CEAM", True, COL["cyan"]),
                (px+10, y)); y += 18
        hline()

        # ── Mode badge ────────────────────────────────────────────────────────
        if mode == "train":
            badge_col = (200, 100, 20)
            badge_txt = "  TRAINING  "
        else:
            badge_col = (22, 130, 48)
            badge_txt = "  DEMO  "
        bts  = ft["mdb"].render(badge_txt, True, (255,255,255))
        brect = pygame.Rect(px+10, y, bts.get_width()+4, bts.get_height()+4)
        pygame.draw.rect(sc, badge_col, brect, border_radius=5)
        sc.blit(bts, (px+12, y+2))
        y += bts.get_height() + 8

        # Stats
        if mode == "train":
            txt(f"Episode:      {episode} / {TRAIN_EPISODES}  (training)", "md", COL["text"])
        else:
            demo_ep = episode - TRAIN_EPISODES
            txt(f"Training: {TRAIN_EPISODES} done  |  Demo run: {demo_ep}", "md", COL["green"])

        txt(f"\u03b5 (explore):   {agent.eps:.3f}", "md", COL["text"])
        if agent.rewards_hist:
            last_r = agent.rewards_hist[-1]
            best_r = max(agent.rewards_hist)
            txt(f"Last reward:  {last_r:.1f}   Best: {best_r:.1f}",
                "md", COL["cyan"])
        if agent.steps_hist:
            txt(f"Last steps:   {agent.steps_hist[-1]}", "md", COL["text"])
        if mode == "demo" and self.best_path:
            txt(f"Optimal path: {len(self.best_path)} steps", "mdb", COL["green"])
        hline()

        # ── Reward chart ──────────────────────────────────────────────────────
        section_header("Episode Rewards")
        y -= 3
        cx2 = px+10; cw = PANEL_W-22; ch = 44
        pygame.draw.rect(sc, (16,22,38), (cx2, y, cw, ch))
        if len(agent.rewards_hist) > 1:
            recent = agent.rewards_hist[-min(70, len(agent.rewards_hist)):]
            lo, hi = min(recent), max(recent)
            rng    = max(hi-lo, 1)
            bw     = max(2, cw // len(recent))
            for i, rv in enumerate(recent):
                bh  = max(2, int((rv-lo)/rng * (ch-4)))
                col = (75, 220, 75) if rv >= 0 else (220, 65, 65)
                pygame.draw.rect(sc, col,
                                 (cx2+i*bw, y+ch-bh-2, bw-1, bh))
        pygame.draw.rect(sc, (45,58,92), (cx2, y, cw, ch), 1)
        y += ch + 8
        hline()

        # ── OpenCV detection bars ─────────────────────────────────────────────
        section_header("OpenCV State Detection")
        BX = px+110; BW = PANEL_W-126
        DETECT = [
            ("road",     "Road",     (85,170,85)),
            ("building", "Building", (70,100,160)),
            ("obstacle", "Obstacle", (200,50,50)),
            ("goal",     "Goal",     (255,195,30)),
            ("agent",    "Agent",    (200,200,200)),
        ]
        for key, lbl, col in DETECT:
            pct = cv_stats.get(key, 0.0)
            sc.blit(ft["sm"].render(f"{lbl}:", True, COL["text"]),
                    (px+10, y+1))
            pygame.draw.rect(sc, (22,28,48), (BX, y+2, BW, 11))
            fw = int(BW * clamp(pct/20.0, 0, 1))
            if fw > 0:
                pygame.draw.rect(sc, col, (BX, y+2, fw, 11))
            sc.blit(ft["xs"].render(f"{pct:.1f}%", True, COL["subtext"]),
                    (BX+BW+3, y+2))
            y += 15
        y += 3
        hline()

        # ── OpenCV composite image ────────────────────────────────────────────
        section_header("OpenCV View (colour segmentation)")
        comp_h = 90; comp_w = PANEL_W-22
        if cv_masks:
            comp = np.zeros((comp_h, comp_w, 3), dtype=np.uint8)
            rgb_map = {
                "road":     np.array([85,  170,  85], dtype=np.uint8),
                "building": np.array([70,  100, 160], dtype=np.uint8),
                "obstacle": np.array([200,  50,  50], dtype=np.uint8),
                "goal":     np.array([255, 195,  30], dtype=np.uint8),
                "agent":    np.array([240, 240, 240], dtype=np.uint8),
            }
            for key, cc in rgb_map.items():
                if key in cv_masks:
                    m = cv2.resize(cv_masks[key], (comp_w, comp_h),
                                   interpolation=cv2.INTER_NEAREST)
                    comp[m > 0] = cc
            comp_surf = pygame.surfarray.make_surface(
                np.ascontiguousarray(np.transpose(comp, (1, 0, 2))))
            sc.blit(comp_surf, (px+10, y))
            pygame.draw.rect(sc, (50,65,100), (px+10, y, comp_w, comp_h), 1)
        else:
            pygame.draw.rect(sc, (16,22,38), (px+10, y, comp_w, comp_h))
            sc.blit(ft["sm"].render("(initialising...)", True, COL["dim"]),
                    (px+14, y+4))
        y += comp_h + 6
        hline()

        # ── Q-table mini heatmap ──────────────────────────────────────────────
        hint = "SPACE: overlay on grid" if not show_heatmap else "heatmap ON"
        section_header(f"Q-Table  ({hint})")
        cs   = 17
        qx0  = px + (PANEL_W - COLS*cs) // 2
        q_lo = float(np.min(agent.Q))
        q_rng = max(float(np.max(agent.Q) - q_lo), 1e-6)

        for r in range(ROWS):
            for c in range(COLS):
                mx = qx0 + c*cs
                my = y   + r*cs
                ct = env.state_map[r, c]
                if ct == OBSTACLE:
                    pygame.draw.rect(sc, (55,18,18), (mx, my, cs-1, cs-1))
                elif (r,c) == GOAL_POS:
                    pygame.draw.rect(sc, (165,128,14), (mx, my, cs-1, cs-1))
                else:
                    norm  = clamp((float(np.max(agent.Q[r,c])) - q_lo)/q_rng, 0, 1)
                    green = int(norm * 200)
                    red   = int((1-norm) * 200)
                    pygame.draw.rect(sc, (red, green, 30), (mx, my, cs-1, cs-1))
                best = int(np.argmax(agent.Q[r, c]))
                at   = ft["xs"].render(ARROWS[best], True, (0,0,0))
                sc.blit(at, (mx+(cs-at.get_width())//2,
                             my+(cs-at.get_height())//2))
                if (r,c) == agent_pos:
                    pygame.draw.rect(sc, (255,255,255), (mx,my,cs-1,cs-1), 2)
        y += ROWS*cs + 6
        hline()

        # ── Legend ────────────────────────────────────────────────────────────
        LEG = [
            ("Gate 3",   COL[START]),
            ("Road",     COL[ROAD]),
            ("Building", COL[BUILDING]),
            ("Obstacle", COL[OBSTACLE]),
            ("Gate 1", COL[GOAL]),
            ("Agent",    COL["agent"]),
        ]
        for i, (lbl, col) in enumerate(LEG):
            lx = px+10 + (i%3)*140
            ly = y     + (i//3)*16
            pygame.draw.rect(sc, col,         (lx,   ly+2, 10, 10))
            pygame.draw.rect(sc, (75,90,125), (lx,   ly+2, 10, 10), 1)
            sc.blit(ft["sm"].render(lbl, True, COL["text"]), (lx+13, ly))

    def tick_anim(self, dt):
        self.anim += dt * 4.5


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(
        "MAHE Bengaluru Campus Navigator  |  Q-Learning + OpenCV  |  CEAM")
    clock = pygame.time.Clock()

    env      = CampusGrid(seed=42)
    agent    = QAgent()
    renderer = Renderer(screen)
    observer = CVObserver()

    pos       = START_POS
    ep_reward = 0.0
    ep_steps  = 0
    episode   = 0
    mode      = "train"
    fast_mode = True
    demo_wait = 0

    cv_masks = {}
    cv_stats = {}
    cv_tick  = 0
    show_heatmap = False

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        renderer.tick_anim(dt)

        # ── Events ────────────────────────────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    show_heatmap = not show_heatmap
                elif ev.key == pygame.K_v:
                    fast_mode = not fast_mode
                elif ev.key == pygame.K_r:
                    env      = CampusGrid(seed=random.randint(0, 99999))
                    agent    = QAgent()
                    pos      = START_POS
                    ep_reward = ep_steps = episode = 0
                    mode      = "train"
                    fast_mode = True
                    demo_wait = 0
                    renderer.trail = []
                    renderer.best_path = []
                    cv_masks = {}; cv_stats = {}

        # ── Steps this frame ──────────────────────────────────────────────────
        if mode == "train" and fast_mode:
            steps_this_frame = FAST_STEPS_PER_FR
        elif mode == "demo":
            demo_wait -= 1
            steps_this_frame = 1 if demo_wait <= 0 else 0
            if demo_wait <= 0:
                demo_wait = DEMO_DELAY_FRAMES
        else:
            steps_this_frame = 1

        # ── Simulation ────────────────────────────────────────────────────────
        for _ in range(steps_this_frame):
            if episode >= TRAIN_EPISODES and mode == "train":
                mode      = "demo"
                fast_mode = False
                pos       = START_POS
                ep_reward = ep_steps = 0
                renderer.trail     = []
                renderer.best_path = agent.greedy_path()
                break

            if pos == GOAL_POS:
                agent.end_episode(ep_reward, ep_steps)
                episode  += 1
                pos        = START_POS
                ep_reward  = ep_steps = 0
                renderer.trail = []
                if mode == "demo" or not fast_mode:
                    renderer.best_path = agent.greedy_path()
                continue

            action          = agent.act(pos)
            nr, nc, reward, done = env.step(pos[0], pos[1], action)
            new_pos         = (nr, nc)
            if mode == "train":
                agent.update(pos, action, reward, new_pos, done)
            pos        = new_pos
            ep_reward += reward
            ep_steps  += 1
            renderer.trail.append(pos)
            if len(renderer.trail) > 35:
                renderer.trail.pop(0)

        # ── OpenCV (every 10 frames) ──────────────────────────────────────────
        cv_tick += 1
        if cv_tick % 10 == 0:
            grid_surf = screen.subsurface((0, 0, GRID_W, GRID_H))
            frame_rgb = np.ascontiguousarray(
                np.transpose(pygame.surfarray.array3d(grid_surf), (1, 0, 2))
            ).astype(np.uint8)
            cv_masks, cv_stats = observer.observe(frame_rgb)

        # ── Draw ──────────────────────────────────────────────────────────────
        screen.fill(COL["panel"])
        renderer.draw_grid(env, agent, pos, show_heatmap, ep_steps, mode)
        renderer.draw_panel(env, agent, pos, mode,
                            cv_masks, cv_stats, show_heatmap, episode)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
