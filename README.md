# 🎓 MAHE Campus Navigator — Q-Learning + OpenCV

> **CEAM | Centre of Excellence for Autonomous Mobility**
> Computer Vision & AI Week — Week 6 Project
> Manipal Academy of Higher Education, Bengaluru

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x%2F5.x-green?logo=opencv)](https://opencv.org)
[![Pygame](https://img.shields.io/badge/Pygame-2.x-yellow)](https://pygame.org)
[![Algorithm](https://img.shields.io/badge/Algorithm-Q--Learning-orange)]()
[![CEAM](https://img.shields.io/badge/CEAM-Autonomous%20Mobility-red)]()

---

## 🎬 Demo

📹 **[Watch Full Demo Video](https://drive.google.com/file/d/1DLDFAwXk7Bv62P0so1Oemq_lVpqKuSh9/view?usp=sharing)**

The MAHE-AV (with Honey on board) learns to navigate from **Gate 3** to **Gate 1** across the MAHE Bengaluru campus, dodging stray dogs and students, entirely through trial-and-error Q-Learning.

---

## 📌 What This Project Does

This project simulates an **autonomous vehicle navigation task** on a 10×10 grid modelled after the real MAHE Bengaluru campus layout. Two AI techniques work together:

| Component | Role |
|---|---|
| **OpenCV** | Reads the rendered Pygame frame using HSV colour segmentation to detect roads, buildings, obstacles, and the goal — acting as the AV's camera/perception layer |
| **Q-Learning** | Tabular reinforcement learning agent that learns through trial and error which moves lead to Gate 1 and which lead to collisions |

After **350 training episodes**, the agent switches to **Demo mode** and runs the optimal learned path live, with the route overlaid in green on the grid.

---

## 🏫 Campus Grid Layout

The 10×10 grid maps real MAHE Bengaluru landmarks to cells:

```
(0,9) GATE 1  ← destination         (9,0) GATE 3  ← start
  BIO LAB  |  PHYS LAB  |  ...  |  MED CTR  |  PHARMACY
  CHEM LAB |  CS LAB    |  ...  |  CLINIC   |  COUNSEL
  ...
  ADMIN    |  FINANCE   |  ...  |  MARC     |  RESEARCH
  ...
  LIBRARY  |  READING RM|  ...  |  SPORTS   |  BBALL CT
  E-LIBRARY|  SEMINAR   |  ...  |  TRACK    |  GROUND
```

**Cell types:**
- 🟩 **Green** — Road / open path
- 🟦 **Blue** — Campus building zones (navigable, −1 step cost)
- 🟥 **Red** — Obstacle: Stray dog or student (blocks movement, −10 penalty)
- 🟨 **Gold** — Gate 1 (destination, +100 reward)
- 🟧 **Orange** — Gate 3 (starting position)

---

## 🔧 Project Structure

```
MAHE-Campus-Navigator/
│
├── main.py           # Pygame visualisation + training loop
├── agent.py          # Q-Learning agent (epsilon-greedy, Bellman update)
├── cv_observer.py    # OpenCV HSV colour segmentation observer
├── grid_world.py     # Campus environment, zone layout, step function
└── README.md
```

---

## ⚙️ Installation

```bash
# Clone the repo
git clone https://github.com/Shreeyukta2806/MAHE-Campus-Navigator.git
cd MAHE-Campus-Navigator

# Install dependencies
pip install pygame numpy opencv-python
```

Requires **Python 3.9 or higher**.

---

## ▶️ How to Run

```bash
python main.py
```

**Controls:**

| Key | Action |
|---|---|
| `SPACE` | Toggle Q-value heatmap overlay on the grid |
| `V` | Toggle training speed (fast train ↔ slow demo) |
| `R` | Reset with a new random obstacle layout |
| `ESC` | Quit |

---

## 🧠 How It Works

### 1. Environment (`grid_world.py`)
- 10×10 grid with 32 named building zones mirroring the real campus
- 14 obstacles (stray dogs / students) randomly placed on road cells
- A protected buffer around Gate 3 and Gate 1 ensures the path is always solvable
- `step(r, c, action)` returns `(new_r, new_c, reward, done)`

### 2. Q-Learning Agent (`agent.py`)
- **State:** `(row, col)` — current grid cell
- **Actions:** Up / Down / Left / Right (4 actions)
- **Q-table:** `numpy` array of shape `(10, 10, 4)`, initialised to zero
- **Update rule:** Bellman TD(0)

```
Q(s,a) ← Q(s,a) + α [ r + γ · max Q(s',a') − Q(s,a) ]
```

- **Hyperparameters:** α = 0.15, γ = 0.92, ε starts at 1.0, decays × 0.995 per episode down to 0.05
- After 350 episodes the agent finds Gate 1 in ~19 steps, achieving reward ~83

### 3. OpenCV Observer (`cv_observer.py`)
Every 10 rendered frames, the Pygame surface is captured as a numpy array and passed to OpenCV:

```python
hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
road_mask = cv2.inRange(hsv, [35,60,60], [85,255,255])    # green
obs_mask  = cv2.inRange(hsv, [0,120,80], [10,255,255])    # red
goal_mask = cv2.inRange(hsv, [18,140,200], [35,255,255])  # gold
```

The resulting masks + coverage percentages are displayed live in the panel, showing what the AV's perception pipeline "sees."

### 4. Visualisation (`main.py`)
- Left: 10×10 campus grid with animated agent, obstacles, and path arrows
- Right panel: episode reward chart, OpenCV segmentation bars, CV composite view, Q-table heatmap with best-action arrows per cell
- Bottom strip: live mode indicator, step counter, and learned path length

---

## 📊 Results

| Metric | Value |
|---|---|
| Training episodes | 350 |
| Final ε (exploration rate) | ~0.17 |
| Best episode reward | 83.0 |
| Optimal path length | 19 steps |
| Training time | ~10 seconds on modern hardware |

The reward chart shows clear convergence — early episodes have noisy negative rewards, later episodes consistently reach Gate 1 with positive reward.

---

## 🗂️ Technologies Used

- **Python 3.11**
- **Pygame 2.x** — grid rendering and game loop
- **OpenCV 5.x** — HSV colour segmentation (perception layer)
- **NumPy** — Q-table and array operations
- **Q-Learning** — tabular reinforcement learning

---

## 👩‍💻 Author

**Shreeyukta Priya**
Student, Manipal Academy of Higher Education (MAHE) Bengaluru
Centre of Excellence for Autonomous Mobility (CEAM)
IEEE SMC | IEEE CIS Research

---

## 📄 License

This project is submitted as part of the CEAM Computer Vision & AI Week programme at MAHE Bengaluru.
