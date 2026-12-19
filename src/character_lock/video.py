"""Video identity gate: sample frames, score each against the gallery, judge the series.

Rule (adapted from the first production vault's D-015): the clip passes when
  - median face score over frames that show a face >= threshold, and
  - no run of `max_low_run` consecutive face frames scores below `low` (a drifting stretch the eye notices), and
  - at least `min_face_share` of sampled frames show a face (otherwise the gate has nothing to judge).
"""
import numpy as np


def judge_series(scores, threshold, low, max_low_run=3, min_face_share=0.3):
    """scores: list of float or None (None = no face in that sample). Returns a verdict dict."""
    face = [s for s in scores if s is not None]
    share = len(face) / len(scores) if scores else 0.0
    run = worst = 0
    for s in scores:
        if s is None:
            continue
        run = run + 1 if s < low else 0
        worst = max(worst, run)
    med = float(np.median(face)) if face else None
    reasons = []
    if share < min_face_share:
        reasons.append(f"face visible in {share:.0%} of samples < {min_face_share:.0%}")
    if med is None or med < threshold:
        reasons.append(f"median {med} < {threshold}")
    if worst >= max_low_run:
        reasons.append(f"{worst} consecutive face samples < {low}")
    return {"samples": len(scores), "face_share": round(share, 3), "median": None if med is None else round(med, 4),
            "min": None if not face else round(min(face), 4), "longest_low_run": worst, "pass": not reasons, "reasons": reasons}


def sample_scores(path, gallery, embedder, fps=2.0):
    """Score `fps` frames per second of a video; returns (timestamps, scores)."""
    import cv2
    from .calibrate import score
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    ts, out, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            s = score(embedder.faces(frame), gallery)
            ts.append(round(i / src_fps, 2)); out.append(None if s is None else s["centroid_cos"])
        i += 1
    cap.release()
    return ts, out
