"""Pure calibration maths for an identity gate (no models, unit-testable with synthetic embeddings)."""
import numpy as np


def normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def centroid(gallery: np.ndarray) -> np.ndarray:
    return normalise(normalise(gallery).mean(0))


def leave_one_out(gallery: np.ndarray) -> np.ndarray:
    """Cosine of each gallery face to the centroid of the others: how far a TRUE match can drop."""
    g = normalise(gallery)
    if len(g) < 2:
        raise ValueError("gallery needs at least 2 faces for leave-one-out")
    out = []
    for i in range(len(g)):
        c = centroid(np.delete(g, i, 0))
        out.append(float(g[i] @ c))
    return np.array(out)


def score(face_embs: np.ndarray, gallery: np.ndarray) -> dict | None:
    """Best face in an image vs the gallery: centroid_cos and mean of top-3 gallery cosines."""
    if face_embs is None or len(face_embs) == 0:
        return None
    g = normalise(gallery); c = centroid(g); best = None
    for e in normalise(face_embs):
        cc = float(e @ c)
        t3 = float(np.sort(g @ e)[-min(3, len(g)):].mean())
        if best is None or cc > best[0]:
            best = (cc, t3)
    return {"centroid_cos": round(best[0], 4), "top3_cos": round(best[1], 4)}


def pick_threshold(positives, negatives, min_reject=1.0, min_accept=0.90):
    """Lowest threshold that rejects >= min_reject (default: all) known-wrong faces AND keeps >= min_accept true faces.
    Returns (threshold, accept_rate, reject_rate) or None when the two sets cannot be separated that well."""
    pos = np.asarray(positives, dtype=float); neg = np.asarray(negatives, dtype=float)
    if len(pos) == 0:
        raise ValueError("need positives")
    for t in sorted(set(np.concatenate([pos, neg]).tolist())):  # exact values: rounding can push t above a true face
        reject = float((neg < t).mean()) if len(neg) else 1.0
        accept = float((pos >= t).mean())
        if reject >= min_reject and accept >= min_accept:
            return float(t), accept, reject
    return None
