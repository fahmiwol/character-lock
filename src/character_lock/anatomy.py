"""Anatomy gate for a standing full-body figure (front view): silhouette widths and vertical proportions.

Why: an owner rejected sheets that passed identity and tattoo gates as "too heavy", "shoulders broad like a man" and
"not proportional when you draw straight lines from the reference". Each complaint maps to a measurable ratio:

- D/H, C/H, W/H, B/H: silhouette width at shoulder (deltoid caps), upper chest, waist, hip rows, divided by the
  hair-free height H = ankle_y - shoulder_y. Rows are t = 0..0.08, 0.26..0.34, 0.55..0.65, 0.98..1.08 of the
  shoulder->hip span, widths are the foreground run through the body midline (median of three rows).
- D/B: shoulder over hip width. Calibrated: adult anthropometry (bideltoid / hip breadth) is about 1.28 for women and
  1.48 for men; rendered CC0 base meshes measured through the same estimator give 1.30 and 1.50.
- hip_frac, knee_frac: landmark height as a fraction of head-top -> ankle; thigh_calf = (knee-hip)/(ankle-knee).

Bands are NOT built in: they come from the character's own approved references and are frozen before candidates are
measured (see docs/02-arsitektur/ANATOMI-TUBUH.md). The three-quarter view is report-only.
"""
import numpy as np

ROWS = {"D": (0.0, 0.04, 0.08), "C": (0.26, 0.30, 0.34), "W": (0.55, 0.60, 0.65), "B": (0.98, 1.03, 1.08)}


def _run(row, x):
    x = int(np.clip(round(x), 0, len(row) - 1))
    if not row[x]:
        return 0
    a = b = x
    while a > 0 and row[a - 1]:
        a -= 1
    while b < len(row) - 1 and row[b + 1]:
        b += 1
    return b - a + 1


def _y(kp, *names):
    return float(np.mean([kp[n][1] for n in names]))


def measure(mask, kp):
    """Ratios from a person mask (bool HxW) and keypoints (name -> (x, y, vis, z), marks.LM_BODY names)."""
    h = mask.shape[0]
    sh = _y(kp, "l_shoulder", "r_shoulder"); hp = _y(kp, "l_hip", "r_hip")
    kn = _y(kp, "l_knee", "r_knee"); an = max(kp["l_ankle"][1], kp["r_ankle"][1])
    cx = (kp["l_hip"][0] + kp["r_hip"][0]) / 2
    top = int(np.where(mask.any(axis=1))[0].min())
    hs = an - sh; total = an - top
    width = {}
    for k, ts in ROWS.items():
        vals = []
        for t in ts:
            y = int(sh + t * (hp - sh))
            vals.append(_run(mask[y], cx) if 0 <= y < h else 0)
        width[k] = float(np.median(vals))
    shoulder_lm = abs(kp["l_shoulder"][0] - kp["r_shoulder"][0])
    merged = width["W"] > 1.6 * shoulder_lm or width["C"] > 1.6 * shoulder_lm     # arms glued into the torso run
    out = {k + "/H": round(v / hs, 4) for k, v in width.items()}
    out["D/B"] = round(width["D"] / width["B"], 3) if width["B"] else None
    out.update({"hip_frac": round((hp - top) / total, 4), "knee_frac": round((kn - top) / total, 4),
                "thigh_calf": round((kn - hp) / (an - kn), 4), "merged_torso": bool(merged)})
    if merged:
        for k in ("D/H", "C/H", "W/H", "B/H", "D/B"):
            out[k] = None
    return out


def judge(ratios, bands):
    """bands: name -> {"pass": [lo, hi], "edge": margin or [below, above]}. Verdict: pass / edge / fail / unmeasurable (worst wins)."""
    per = {}
    for name, b in bands.items():
        v = ratios.get(name)
        if v is None:
            per[name] = "unmeasurable"; continue
        lo, hi = b["pass"]; e = b.get("edge", 0.0)
        e_lo, e_hi = (e, e) if isinstance(e, (int, float)) else e      # edge: one margin or [below, above]
        if lo <= v <= hi:
            per[name] = "pass"
        elif lo - e_lo <= v <= hi + e_hi:
            per[name] = "edge"
        else:
            per[name] = "fail"
    order = ["pass", "edge", "fail", "unmeasurable"]
    verdict = max(per.values(), key=order.index) if per else "unmeasurable"
    return {"verdict": verdict, "per": per}
