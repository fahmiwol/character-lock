"""Calibrate a head-pose estimator on rendered 3D proxies with known camera geometry (pure maths, no models).

Why: an image generator cannot be trusted to produce a requested camera angle (measured: 0/12 renders of a
"camera >= 25 deg above" request passed), and public datasets are thin above 30 deg. A CC0 mannequin rendered at
known camera elevation, head bow and yaw gives exact ground truth for as many angles as needed.

Geometry (matches scripts/proxy/render_grid.py): subject faces -Y, +Z is up. The camera sits on a sphere around
the eyes at `elev` above the horizon and `yaw` around +Z. The head bows forward (chin down) by `bow` about +X.
True pitch = angle of the eye->camera ray above the head's own horizontal plane (positive = camera above).

Measured on the first proxy grid (2026-12-21, 45 renders, one mannequin, 35 mm):
- camera-above reads at slope ~0.82 up to 40 deg true; head bow at ~0.95;
- no face is detected at true pitch >= 45 deg -> those cells are NOT ASSESSABLE by this estimator;
- head pose alone cannot tell camera-above from head-bow; the 2D torso ratio (hip-mid to shoulder-mid over
  shoulder width) falls with camera elevation and barely moves with head bow, but needs visible hips and a
  standing subject.
"""
import datetime as _dt
import json
import math
import random

import numpy as np

SCHEMA = "character-lock/proxy-calibration@1"
VIS_MIN = 0.5  # landmark visibility below this = not seen


def parse_grid(spec):
    """'elev:bow:yaw,...' (degrees) -> list of float triples."""
    out = []
    for item in str(spec).split(","):
        parts = item.strip().split(":")
        if len(parts) != 3:
            raise ValueError(f"grid item {item!r}: need elev:bow:yaw")
        e, b, y = (float(p) for p in parts)
        if not -90 <= e <= 90 or not -90 <= b <= 90 or not -180 <= y <= 180:
            raise ValueError(f"grid item {item!r}: angle out of range")
        out.append((e, b, y))
    return out


def product_grid(elevs, bows, yaws):
    return [(e, b, y) for e in elevs for b in bows for y in yaws]


def _ray(elev, yaw):
    e, a = math.radians(elev), math.radians(yaw)
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def true_pitch(elev, bow, yaw):
    """Degrees of the eye->camera ray above the bowed head's horizontal plane."""
    b = math.radians(bow)
    up = np.array([0.0, -math.sin(b), math.cos(b)])  # head 'up' after a forward bow about +X
    d = float(np.clip(_ray(elev, yaw) @ up, -1.0, 1.0))
    return math.degrees(math.asin(d))


def fit_slope(x, y, n_boot=2000, seed=0):
    """Least-squares line y = slope*x + intercept with a percentile bootstrap 95% CI on the slope."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or len(x) != len(y):
        raise ValueError("need >= 3 paired points")
    k, c = np.polyfit(x, y, 1)
    res = y - (k * x + c)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0:
            continue
        boots.append(np.polyfit(x[i], y[i], 1)[0])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return {"n": int(len(x)), "slope": round(float(k), 4), "intercept": round(float(c), 3),
            "resid_sd": round(float(np.sqrt((res ** 2).sum() / (len(x) - 2))) if len(x) > 2 else 0.0, 3),  # 2 params
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _pt(lm, i, size=(1.0, 1.0)):
    """Landmark i in PIXELS (MediaPipe x, y are normalised to width and height separately: on a 2:3 image a
    ratio taken in normalised units is off by 1.5x; panel 2026-12-21, Neon)."""
    p = lm[i]
    get = (lambda k: p[k]) if isinstance(p, dict) else (lambda k: getattr(p, k))
    return np.array([get("x") * size[0], get("y") * size[1]]), float(get("visibility"))


def torso_ratio(landmarks, vis_min=VIS_MIN, size=(1.0, 1.0)):
    """Pose Landmarker 2D landmarks (33) -> |hip_mid - shoulder_mid| / shoulder width, or None if not seen."""
    if not landmarks or len(landmarks) < 25:
        return None
    pts = {i: _pt(landmarks, i, size) for i in (11, 12, 23, 24)}
    if min(v for _, v in pts.values()) < vis_min:
        return None
    sh = (pts[11][0] + pts[12][0]) / 2; hip = (pts[23][0] + pts[24][0]) / 2
    w = float(np.linalg.norm(pts[11][0] - pts[12][0]))
    return None if w <= 1e-6 else float(np.linalg.norm(hip - sh) / w)


def ear_shoulder_ratio(landmarks, vis_min=VIS_MIN, size=(1.0, 1.0)):
    """Vertical image distance ear-mid -> shoulder-mid over shoulder width (Pose Landmarker 7, 8, 11, 12).
    Ears sit near the head-bow pivot, so a bow barely moves them while a higher camera shortens the neck in the
    image (panel 2026-12-21, Fable). Works on head-and-shoulders frames, unlike torso_ratio. None if not seen."""
    if not landmarks or len(landmarks) < 13:
        return None
    pts = {i: _pt(landmarks, i, size) for i in (7, 8, 11, 12)}
    if min(v for _, v in pts.values()) < vis_min:
        return None
    ear = (pts[7][0] + pts[8][0]) / 2; sh = (pts[11][0] + pts[12][0]) / 2
    w = float(np.linalg.norm(pts[11][0] - pts[12][0]))
    return None if w <= 1e-6 else float((sh[1] - ear[1]) / w)


def dedupe_last(rows, key="f"):
    """truth.jsonl is appended; a re-render repeats names. Keep the last row per name and report how many dropped."""
    seen = {}
    for r in rows:
        seen[r[key]] = r
    return list(seen.values()), len(rows) - len(seen)


def detection_limit(rows):
    seen = sorted(r["pitch_true"] for r in rows if r.get("pitch_raw") is not None)
    miss = sorted(r["pitch_true"] for r in rows if r.get("pitch_raw") is None)
    hi = seen[-1] if seen else None
    lo = miss[0] if miss else None
    return {"highest_detected": hi, "lowest_missed": lo, "clean_cut": hi is None or lo is None or hi < lo}


def split_holdout(keys, frac=0.3, seed=0):
    """Deterministic tune/hold-out split of render keys."""
    ks = sorted(keys)
    random.Random(seed).shuffle(ks)
    n = int(round(len(ks) * frac))
    return sorted(ks[n:]), sorted(ks[:n])


def analyse(rows, truth="pitch_true"):
    """Rows: {elev, bow, yaw, <truth>, pitch_raw|None, torso_ratio|None} -> calibration report.
    truth: "pitch_true" (eye->camera ray) or "pitch_true_axis" (optical axis, what the matrix is expressed in)."""
    base_rows = [r for r in rows if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r["pitch_raw"] is not None]
    if not base_rows:
        raise ValueError("need a detected frontal level render (elev=bow=yaw=0) as baseline")
    base = float(np.median([r["pitch_raw"] for r in base_rows]))
    front = [r for r in rows if r["yaw"] == 0]
    det = [r for r in front if r["pitch_raw"] is not None]
    fits = {}
    sel = {"camera_above": [r for r in det if r["bow"] == 0],
           "head_bow": [r for r in det if r["elev"] == 0],
           "combined_yaw0": det}
    for name, s in sel.items():
        if len(s) >= 3:
            fits[name] = fit_slope([r[truth] for r in s], [r["pitch_raw"] - base for r in s])
    by_e = {}
    for r in front:
        if r.get("torso_ratio") is not None:
            by_e.setdefault(int(round(r["elev"])), []).append(r["torso_ratio"])
    e0 = by_e.get(0, [])
    torso = {"by_elevation": {str(k): round(float(np.mean(v)), 3) for k, v in sorted(by_e.items())},
             "bow_spread_at_elev0": round(float(np.ptp(e0)), 3) if e0 else None}
    return {"truth": truth, "baseline_raw": round(base, 3), "fits": fits, "detection": detection_limit(front), "torso": torso,
            "n_rows": len(rows), "n_detected": sum(r["pitch_raw"] is not None for r in rows)}


def calibration_record(estimator, estimator_sha256, proxy, fits, extra=None):
    return {"schema": SCHEMA, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "estimator": {"name": estimator, "sha256": estimator_sha256}, "proxy": proxy, "fits": fits,
            **({"extra": extra} if extra else {})}


def save_record(rec, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False)


def load_record(path):
    with open(path, encoding="utf-8") as fh:
        rec = json.load(fh)
    if rec.get("schema") != SCHEMA:
        raise ValueError(f"unknown calibration schema {rec.get('schema')!r}")
    return rec


def _binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def _bisect(f, lo=0.0, hi=1.0, it=80):
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def clopper_pearson(k, n, alpha=0.05, one_sided=False):
    """Exact binomial CI for k successes out of n (no scipy). one_sided=True gives the upper bound at level alpha
    with lower bound 0 (use it for error rates: 0 errors in n -> upper = 1 - alpha**(1/n))."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n, n > 0")
    a = alpha if one_sided else alpha / 2
    upper = 1.0 if k == n else _bisect(lambda p: _binom_cdf(k, n, p) <= a)
    if one_sided:
        return 0.0, round(upper, 6)
    lower = 0.0 if k == 0 else _bisect(lambda p: 1 - _binom_cdf(k - 1, n, p) >= a)
    return round(lower, 6), round(upper, 6)


def relative_torso(rows):
    """Add torso_rel = torso_ratio / the same variant's ratio at elev=bow=yaw=0 (None when either is missing)."""
    ref = {r["variant"]: r["torso_ratio"] for r in rows
           if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get("torso_ratio")}
    out = []
    for r in rows:
        base = ref.get(r["variant"])
        t = r.get("torso_ratio")
        out.append({**r, "torso_rel": (t / base) if (t is not None and base) else None})
    return out


def pick_torso_threshold(camera_above, head_bow):
    """Threshold t: ratio < t -> camera above. Best tune accuracy; ties -> middle of the widest gap."""
    cam = sorted(camera_above); bow = sorted(head_bow)
    vals = sorted(set(cam + bow))
    cands = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)] or vals
    best = None
    for t in cands:
        acc = (sum(c < t for c in cam) + sum(b >= t for b in bow)) / (len(cam) + len(bow))
        gap = min([abs(v - t) for v in vals])
        if best is None or (acc, gap) > (best[0], best[1]):
            best = (acc, gap, t)
    return {"threshold": round(best[2], 4), "accuracy": round(best[0], 4), "n": len(cam) + len(bow)}


def torso_accuracy(camera_above, head_bow, threshold):
    k = sum(c < threshold for c in camera_above) + sum(b >= threshold for b in head_bow)
    n = len(camera_above) + len(head_bow)
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else None,
            "ci95": list(clopper_pearson(k, n)) if n else None}


def prediction_residuals(fit, rows):
    """Measured relative pitch minus slope*true+intercept, per variant baseline (frontal render)."""
    base = {r["variant"]: r["pitch_raw"] for r in rows
            if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get("pitch_raw") is not None}
    res = [(r["pitch_raw"] - base[r["variant"]]) - (fit["slope"] * r["pitch_true"] + fit["intercept"])
           for r in rows if r.get("pitch_raw") is not None and r["variant"] in base
           and not (r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0)]  # baseline rows are 0 by construction
    if not res:
        return {"n": 0, "mean": None, "sd": None}
    a = np.asarray(res)
    return {"n": len(a), "mean": round(float(a.mean()), 3), "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 3),
            "max_abs": round(float(np.abs(a).max()), 3)}


def true_pitch_axis(elev, bow, yaw, dist, aim_drop):
    """Pitch of the camera OPTICAL AXIS (face->camera direction along -forward) above the bowed head plane.

    MediaPipe's transformation matrix is expressed in camera axes, so a face away from the image centre reads
    rotated by its off-axis angle. With the camera aimed `aim_drop` metres below the eyes this differs from
    true_pitch (the eye->camera ray) by about atan(aim_drop/dist). Panel review 2026-12-21 (Fable) flagged it."""
    b = math.radians(bow)
    up = np.array([0.0, -math.sin(b), math.cos(b)])
    # eye position after the bow does not matter for directions; put the eyes at the origin
    cam = _ray(elev, yaw) * dist
    aim = np.array([0.0, 0.0, -aim_drop])
    fwd = aim - cam
    fwd /= np.linalg.norm(fwd)
    return math.degrees(math.asin(float(np.clip(-fwd @ up, -1, 1))))


def off_axis_angle(face_y_norm, vfov_deg):
    """Vertical angle of a face centre above the optical axis under a pinhole camera.
    face_y_norm: 0 = top edge, 1 = bottom edge. Positive = face above centre (camera looks up at it)."""
    t = math.tan(math.radians(vfov_deg) / 2)
    return math.degrees(math.atan((0.5 - face_y_norm) * 2 * t))


def calibration_curve(true, measured, edges):
    """Piecewise-linear calibration: median (true, measured) per bin of true angle. The estimator saturates
    (panel 2026-12-21: slope 0.88 over 0-30 deg but 0.66 over 25-40), so one line over-reads high angles."""
    t = np.asarray(true, float); m = np.asarray(measured, float)
    pts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (t >= lo) & (t < hi)
        if k.sum() >= 2:
            pts.append((float(np.median(t[k])), float(np.median(m[k])), int(k.sum())))
    return {"points": [[round(a, 3), round(b, 3), n] for a, b, n in pts], "edges": list(edges)}


def invert(curve, measured):
    """Measured relative pitch -> estimated true pitch by linear interpolation of the curve; None outside it
    (extrapolation is refused: the estimator is blind above its calibrated range)."""
    pts = curve["points"]
    xs = [p[1] for p in pts]; ys = [p[0] for p in pts]
    if len(pts) < 2 or any(b <= a for a, b in zip(xs, xs[1:])) or not xs[0] <= measured <= xs[-1]:
        return None
    return float(np.interp(measured, xs, ys))


def relative_pairs(rows, truth="pitch_true_axis", where=lambda r: True, reading="pitch_raw"):
    """(true - true at the variant's frontal render, raw - raw at it) for detected rows.

    Both sides must be relative: the measured side is baselined on the frontal render, so the truth side must be
    too. Pre-registered round kal2 (2026-12-21) compared relative readings to ABSOLUTE axis truth; the per-lens
    off-axis offset (5-18 deg) then landed in the residual (sd 4.7 deg) and K1 failed for that reason alone.
    `reading` names the estimator field (MediaPipe "pitch_raw", OpenVINO "ov_pitch")."""
    base = {r["variant"]: (r[reading], r[truth]) for r in rows
            if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get(reading) is not None}
    return [(r[truth] - base[r["variant"]][1], r[reading] - base[r["variant"]][0])
            for r in rows if r["variant"] in base and r.get(reading) is not None and where(r)]


def ray_relative(rel_reading, face_y, face_y_base, vfov_deg):
    """Turn a baseline-relative estimator reading (camera axes) into a relative reading of the eye->camera RAY:
    ray pitch = axis pitch - off-axis angle of the face (face above the image centre -> camera looks up at it).
    Needs the vertical field of view (render: lens + sensor; photo: EXIF, else unknown -> do not correct)."""
    return rel_reading - (off_axis_angle(face_y, vfov_deg) - off_axis_angle(face_y_base, vfov_deg))


def best_sign(values, truth):
    """The sign s in {+1, -1} that minimises the mean absolute error of s*value against truth (estimators differ
    in their pitch sign convention; the sign is fixed on the tune set and frozen)."""
    v = np.asarray(values, float); t = np.asarray(truth, float)
    if len(v) == 0 or len(v) != len(t):
        raise ValueError("need paired, non-empty values")
    return 1 if np.abs(v - t).mean() <= np.abs(-v - t).mean() else -1
