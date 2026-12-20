"""View-sphere coverage: which head angles a character's references (and gates) actually cover.

Why: a face gallery built from front and three-quarter references cannot judge a profile; in the first production
vault two correct profile images scored 0.55-0.61 against a 0.65 threshold. The fix is per-view galleries and
thresholds, and the first step is to know which view cells have references at all.

Angles come from the 5 face landmarks (eyes, nose tip, mouth corners), a geometric proxy, not a 3D fit:
  yaw_index   = (nose_x - eye_mid_x) / (half eye distance)   ~0 front, ~±0.5-0.8 three-quarter, larger = near profile
  pitch_index = (nose_y - eye_mid_y) / (mouth_mid_y - eye_mid_y)  ~0.45-0.6 level; lower = looking up, higher = down
Sign of yaw is in IMAGE terms: positive = nose to the image right ("hadap-kanan"), negative = to the image left.
Bins are cut on these indices; degrees are deliberately not claimed until checked against posed references.
"""
import numpy as np

YAW_BINS = [(-9.0, -1.2, "profil-hadap-kiri"), (-1.2, -0.35, "34-hadap-kiri"), (-0.35, 0.35, "depan"),
            (0.35, 1.2, "34-hadap-kanan"), (1.2, 9.0, "profil-hadap-kanan")]
PITCH_BINS = [(-9.0, 0.38, "atas"), (0.38, 0.68, "datar"), (0.68, 9.0, "bawah")]


def angles(lm):
    """lm: 5x2 landmarks (right eye, left eye, nose, right mouth, left mouth). Returns (yaw_index, pitch_index)."""
    lm = np.asarray(lm, float)
    eyes = (lm[0] + lm[1]) / 2; mouth = (lm[3] + lm[4]) / 2
    half = np.linalg.norm(lm[1] - lm[0]) / 2
    yaw = (lm[2][0] - eyes[0]) / half if half > 0 else 0.0
    span = mouth[1] - eyes[1]
    pitch = (lm[2][1] - eyes[1]) / span if span > 0 else 0.5
    return float(yaw), float(pitch)


def cell(yaw, pitch):
    y = next(n for lo, hi, n in YAW_BINS if lo <= yaw < hi)
    p = next(n for lo, hi, n in PITCH_BINS if lo <= pitch < hi)
    return f"{y}/{p}"


def coverage(cells, min_per_cell=3):
    """cells: list of cell names (one per reference face). Returns {cell: count} for every cell in the grid and the
    list of cells below min_per_cell: those views have too few references to build or calibrate a gate."""
    grid = {f"{y}/{p}": 0 for _, _, y in YAW_BINS for _, _, p in PITCH_BINS}
    for c in cells:
        grid[c] += 1
    return grid, [c for c, n in grid.items() if n < min_per_cell]
