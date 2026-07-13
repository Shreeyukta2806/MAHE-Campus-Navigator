"""
cv_observer.py  –  OpenCV Colour-Segmentation Observer
=======================================================
Reads the Pygame-rendered campus grid as an RGB numpy array and uses
HSV colour segmentation to identify each cell type.

This is the "perception layer" of the autonomous vehicle system:
OpenCV plays the role of the AV's camera, telling the Q-agent
what the environment looks like.
"""

import cv2
import numpy as np


# ── Render colours that main.py paints onto the grid ─────────────────────────
#    These MUST match the colours used in main.py's C dict.
RENDER_RGB = {
    "road":     ( 85, 170,  85),   # green
    "building": ( 70, 100, 160),   # blue
    "obstacle": (200,  50,  50),   # red
    "goal":     (255, 195,  30),   # gold
    "start":    (255, 130,   0),   # orange
    "agent":    (240, 240, 240),   # near-white
}

# ── HSV ranges  (OpenCV: H 0–180, S 0–255, V 0–255) ──────────────────────────
_HSV = {
    "road":     ([35,  60,  60], [85,  255, 255]),  # green
    "building": ([95,  60,  60], [130, 255, 255]),  # blue
    "start":    ([10, 150, 180], [18,  255, 255]),  # orange
    "goal":     ([18, 140, 200], [35,  255, 255]),  # gold
    "agent":    ([0,    0, 210], [180,  35, 255]),  # near-white (low sat)
}

# Red (obstacle) wraps around 0°/360° → two sub-ranges
_RED_LO = ([0,  120,  80], [10,  255, 255])
_RED_HI = ([165, 120,  80], [180, 255, 255])


class CVObserver:
    """
    Uses OpenCV HSV colour segmentation to 'perceive' the grid.

    Public API
    ----------
    masks, stats = observer.observe(frame_rgb)
    composite    = observer.composite(masks, h, w)
    """

    def __init__(self) -> None:
        self._k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # ── Core segmentation ────────────────────────────────────────────────────
    def observe(self, frame_rgb: np.ndarray):
        """
        Parameters
        ----------
        frame_rgb : np.ndarray  shape (H, W, 3), dtype uint8, RGB order

        Returns
        -------
        masks : dict[str, np.ndarray]   binary mask per class
        stats : dict[str, float]        % of pixels per class (0–100)
        """
        hsv    = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
        masks  = {}

        # Standard ranges
        for key, (lo, hi) in _HSV.items():
            m = cv2.inRange(hsv,
                            np.array(lo, dtype=np.uint8),
                            np.array(hi, dtype=np.uint8))
            masks[key] = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._k3)

        # Obstacle – two red sub-ranges merged
        r_lo = cv2.inRange(hsv,
                           np.array(_RED_LO[0], dtype=np.uint8),
                           np.array(_RED_LO[1], dtype=np.uint8))
        r_hi = cv2.inRange(hsv,
                           np.array(_RED_HI[0], dtype=np.uint8),
                           np.array(_RED_HI[1], dtype=np.uint8))
        masks["obstacle"] = cv2.morphologyEx(
            cv2.bitwise_or(r_lo, r_hi), cv2.MORPH_OPEN, self._k3)

        # Coverage statistics
        total = max(frame_rgb.shape[0] * frame_rgb.shape[1], 1)
        stats = {
            k: round(np.count_nonzero(v) / total * 100, 1)
            for k, v in masks.items()
        }
        return masks, stats

    # ── Composite visualisation ───────────────────────────────────────────────
    def composite(self, masks: dict, h: int, w: int) -> np.ndarray:
        """
        Blend all masks into one colour composite image.

        Returns
        -------
        np.ndarray  shape (h, w, 3), dtype uint8, RGB order
        """
        out = np.zeros((h, w, 3), dtype=np.uint8)
        for key, rgb in RENDER_RGB.items():
            if key not in masks:
                continue
            m = cv2.resize(masks[key], (w, h),
                           interpolation=cv2.INTER_NEAREST)
            out[m > 0] = rgb
        return out
