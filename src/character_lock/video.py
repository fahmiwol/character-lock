"""Video identity gate: sample frames, score each against the gallery, judge the series.

Calibrated defaults (first production vault, 20 Dec 2026, 4 samples/s, character frames only, eye-labelled tracks):
  median >= 0.55, p10 >= 0.45, no run of 3+ samples < 0.45. Accepted clips: median 0.583/0.704, p10 0.485/0.650,
  longest run 2/0. Drifted clips: run 6-49 or median 0.32-0.52. Only 2 accepted clips: re-calibrate as more arrive.

Rule (adapted from the first production vault's D-015): the clip passes when
  - median face score over frames that show a face >= threshold, and
  - no run of `max_low_run` consecutive face frames scores below `low` (a drifting stretch the eye notices), and
  - at least `min_face_share` of sampled frames show a face (otherwise the gate has nothing to judge).
"""
import numpy as np


def judge_series(scores, threshold, low, max_low_run=3, min_face_share=0.3, p10_min=None):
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
    p10 = float(np.percentile(face, 10)) if face else None
    if p10_min is not None and (p10 is None or p10 < p10_min):
        reasons.append(f"p10 {None if p10 is None else round(p10, 4)} < {p10_min}")
    if worst >= max_low_run:
        reasons.append(f"{worst} consecutive face samples < {low}")
    return {"samples": len(scores), "face_share": round(share, 3), "median": None if med is None else round(med, 4),
            "min": None if not face else round(min(face), 4), "p10": None if p10 is None else round(p10, 4), "longest_low_run": worst, "pass": not reasons, "reasons": reasons}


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


def detect_clip(path, gallery, embedder, fps=4.0):
    """Per sample: [(t, box, emb, centroid_cos)] for every face. Used by track.build_tracks."""
    import cv2
    from .calibrate import centroid, normalise
    c = centroid(gallery)
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = round(i / src_fps, 2)
            out.append([(t, box, e, float(normalise(e) @ c)) for box, e in embedder.detect(frame)])
        i += 1
    cap.release()
    return out
