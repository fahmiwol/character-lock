import numpy as np
import pytest
from character_lock import calibrate


def cluster(center, n, noise, rng):
    return calibrate.normalise(center + rng.normal(0, noise, (n, len(center))))


def test_threshold_separates_true_from_drift():
    rng = np.random.default_rng(0)
    a = calibrate.normalise(rng.normal(size=128)); b = calibrate.normalise(rng.normal(size=128))
    gal = cluster(a, 12, 0.05, rng)
    drift = [calibrate.score(cluster(b, 1, 0.05, rng), gal)["centroid_cos"] for _ in range(30)]
    pos = calibrate.leave_one_out(gal)
    t, acc, rej = calibrate.pick_threshold(pos, drift)
    assert acc >= 0.9 and rej >= 0.95
    assert min(pos) >= t > max(drift)


def test_threshold_none_when_sets_overlap():
    assert calibrate.pick_threshold([0.5, 0.6], [0.7, 0.8]) is None


def test_score_picks_best_face_and_handles_empty():
    rng = np.random.default_rng(1)
    a = calibrate.normalise(rng.normal(size=64)); gal = cluster(a, 5, 0.05, rng)
    other = calibrate.normalise(rng.normal(size=(1, 64)))
    s = calibrate.score(np.vstack([other, gal[:1]]), gal)
    assert s["centroid_cos"] > 0.9
    assert calibrate.score(np.empty((0, 64)), gal) is None


def test_leave_one_out_needs_two_faces():
    with pytest.raises(ValueError):
        calibrate.leave_one_out(np.ones((1, 4)))
