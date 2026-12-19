"""Per-person face tracks in a clip, so a video gate judges only the locked character.

Why tracks and not per-frame "best face": in a scene with other people, frames where the character is absent score low
and look like drift; and if drifted frames were simply dropped as "someone else", real drift would be hidden.
A track (same box position over consecutive samples, same person by embedding) is assigned to the character as a
WHOLE by its median gallery score, so drifted frames inside the character's own track are kept and judged.
"""
from dataclasses import dataclass, field

import numpy as np


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter) if inter > 0 else 0.0


@dataclass
class Track:
    id: int
    samples: list = field(default_factory=list)   # (sample_index, t, box, emb, score)

    @property
    def last(self):
        return self.samples[-1]

    def median_score(self):
        return float(np.median([s[4] for s in self.samples]))

    def mean_emb(self):
        m = np.mean([s[3] for s in self.samples], 0)
        return m / np.linalg.norm(m)


def build_tracks(detections, min_iou=0.3, min_same=0.35, max_gap=2):
    """detections: list per sample of [(t, box, emb, score)]. Greedy association by IoU + embedding similarity.
    A face joins the active track with the best IoU (>= min_iou) whose mean embedding is similar (>= min_same)
    and that was seen within max_gap samples; otherwise it starts a new track."""
    tracks, nid = [], 0
    for i, dets in enumerate(detections):
        taken = set()
        for t, box, emb, score in sorted(dets, key=lambda d: -d[1][2] * d[1][3]):
            best, best_iou = None, min_iou
            for tr in tracks:
                if tr.id in taken or i - tr.last[0] > max_gap:
                    continue
                o = iou(tr.last[2], box)
                if o >= best_iou and float(emb @ tr.mean_emb()) >= min_same:
                    best, best_iou = tr, o
            if best is None:
                best = Track(nid); nid += 1; tracks.append(best)
            best.samples.append((i, t, box, emb, score)); taken.add(best.id)
    return tracks


def character_series(detections, tracks, id_level, n_samples):
    """Per-sample score of the locked character: the face from a track whose median >= id_level (best one if several);
    None when the character is not on screen. Returns (series, kept_track_ids)."""
    keep = {tr.id for tr in tracks if tr.median_score() >= id_level}
    series = [None] * n_samples
    for tr in tracks:
        if tr.id not in keep:
            continue
        for i, _, _, _, s in tr.samples:
            if series[i] is None or s > series[i]:
                series[i] = s
    return series, sorted(keep)


def assign_cast(tracks, cast_centroids, target):
    """Cast mode: each track goes to the cast member whose centroid is closest to the track's mean embedding.
    Needed because a character's own extreme expressions (eyes shut, hands on face) can score as low as other people
    against her own gallery (measured: 0.17-0.30 vs other people 0.07-0.43). Returns ids of tracks assigned to target."""
    keep = []
    for tr in tracks:
        m = tr.mean_emb()
        name = max(cast_centroids, key=lambda n: float(m @ cast_centroids[n]))
        if name == target:
            keep.append(tr.id)
    return keep
