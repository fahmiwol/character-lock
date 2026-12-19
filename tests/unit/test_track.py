import numpy as np
from character_lock.track import build_tracks, character_series, iou

rng = np.random.default_rng(3)
def unit(v): return v / np.linalg.norm(v)
HERO, OTHER = unit(rng.normal(size=32)), unit(rng.normal(size=32))
def jitter(v, n=0.05): return unit(v + rng.normal(0, n, v.shape))


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_other_person_is_not_counted_and_drift_inside_track_is_kept():
    dets = []
    for i in range(10):
        d = [(i, (100 + i, 100, 80, 80), jitter(HERO), 0.30 if i in (4, 5, 6) else 0.75),   # hero drifts mid-clip
             (i, (400, 100, 80, 80), jitter(OTHER), 0.20)]                                   # husband stays low
        if i >= 8:
            d = d[1:]                                                                        # hero leaves frame
        dets.append(d)
    tracks = build_tracks(dets)
    assert len(tracks) == 2
    series, kept = character_series(dets, tracks, id_level=0.45, n_samples=10)
    assert series[4] == 0.30 and series[5] == 0.30          # drift kept, not dropped as "someone else"
    assert series[8] is None and series[9] is None          # absent hero = no face, not a low score
    assert all(s != 0.20 for s in series if s is not None)  # husband never scored as hero


def test_cast_mode_keeps_low_scoring_expression_of_the_character():
    from character_lock.track import assign_cast
    dets = [[(i, (100, 100, 80, 80), jitter(HERO, 0.3), 0.2), (i, (400, 100, 80, 80), jitter(OTHER), 0.25)] for i in range(5)]
    tracks = build_tracks(dets)
    keep = assign_cast(tracks, {"target": HERO, "husband": OTHER}, "target")
    kept_x = {s[2][0] for t in tracks if t.id in keep for s in t.samples}
    kept_n = sum(len(t.samples) for t in tracks if t.id in keep)
    assert kept_x == {100} and kept_n == 5   # every hero sample kept, no husband sample
