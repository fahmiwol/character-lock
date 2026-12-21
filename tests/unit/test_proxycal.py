import json
import math
import os

import numpy as np
import pytest

from character_lock import proxycal as pc

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "proxy_grid1_measured.jsonl")


def test_grid_spec_parses_and_rejects_bad_items():
    assert pc.parse_grid("0:0:0,30:10:-45") == [(0.0, 0.0, 0.0), (30.0, 10.0, -45.0)]
    with pytest.raises(ValueError):
        pc.parse_grid("30:10")
    with pytest.raises(ValueError):
        pc.parse_grid("95:0:0")          # elevation beyond straight down is not a camera pose


def test_product_grid_is_the_cartesian_product():
    g = pc.product_grid([0, 20], [0, 10], [0])
    assert g == [(0, 0, 0), (0, 10, 0), (20, 0, 0), (20, 10, 0)]


def test_true_pitch_frontal_is_elevation_plus_bow():
    for e, b in [(0, 0), (25, 0), (0, 30), (20, 20), (40, 10)]:
        assert pc.true_pitch(e, b, 0) == pytest.approx(e + b, abs=1e-9)


def test_true_pitch_is_symmetric_in_yaw_and_shrinks_bow_at_profile():
    assert pc.true_pitch(20, 10, 45) == pytest.approx(pc.true_pitch(20, 10, -45))
    # at a pure side view a forward head bow tilts the face away from the camera ray, not toward it
    assert pc.true_pitch(0, 30, 90) == pytest.approx(0.0, abs=1e-9)
    assert pc.true_pitch(30, 0, 90) == pytest.approx(30.0, abs=1e-9)


def test_fit_slope_recovers_a_known_line_and_its_ci_covers_the_truth_most_of_the_time():
    x = np.repeat(np.arange(0, 41, 5.0), 6)
    hits, slopes = 0, []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        y = 0.8 * x + 0.5 + rng.normal(0, 1.0, len(x))
        f = pc.fit_slope(x, y, n_boot=300, seed=seed)
        hits += f["ci95"][0] <= 0.8 <= f["ci95"][1]
        slopes.append(f["slope"])
    assert f["n"] == len(x) and f["resid_sd"] == pytest.approx(1.0, abs=0.3)
    assert abs(np.mean(slopes) - 0.8) < 0.01
    assert hits / 60 >= 0.85            # nominal 95%; percentile bootstrap runs a little narrow at n=54


def test_fit_slope_refuses_too_few_points():
    with pytest.raises(ValueError):
        pc.fit_slope([0, 10], [0, 8])


def _lm(sh_y=0.30, hip_y=0.60, sh_w=0.34, vis=0.99):
    pts = [{"x": 0.5, "y": 0.5, "visibility": 0.99} for _ in range(33)]
    pts[11] = {"x": 0.5 - sh_w / 2, "y": sh_y, "visibility": vis}
    pts[12] = {"x": 0.5 + sh_w / 2, "y": sh_y, "visibility": vis}
    pts[23] = {"x": 0.45, "y": hip_y, "visibility": vis}
    pts[24] = {"x": 0.55, "y": hip_y, "visibility": vis}
    return pts


def test_torso_ratio_is_height_over_shoulder_width():
    assert pc.torso_ratio(_lm()) == pytest.approx(0.30 / 0.34)


def test_torso_ratio_is_none_when_hips_or_shoulders_are_not_seen():
    assert pc.torso_ratio(_lm(vis=0.2)) is None
    assert pc.torso_ratio(None) is None


def test_detection_limit_reports_highest_seen_and_lowest_missed():
    rows = [{"pitch_true": 30, "pitch_raw": 25.0}, {"pitch_true": 40, "pitch_raw": 33.0},
            {"pitch_true": 45, "pitch_raw": None}, {"pitch_true": 50, "pitch_raw": None}]
    assert pc.detection_limit(rows) == {"highest_detected": 40, "lowest_missed": 45, "clean_cut": True}


def test_split_holdout_is_deterministic_and_disjoint():
    keys = [f"k{i}" for i in range(40)]
    a1, b1 = pc.split_holdout(keys, frac=0.3, seed=7)
    a2, b2 = pc.split_holdout(keys, frac=0.3, seed=7)
    assert (a1, b1) == (a2, b2)
    assert not set(a1) & set(b1) and len(b1) == 12


def test_calibration_record_is_versioned_and_round_trips(tmp_path):
    rec = pc.calibration_record(estimator="mediapipe-face-landmarker", estimator_sha256="ab" * 32,
                                proxy={"asset": "human-base-meshes-1.4.1", "sha256": "cd" * 32},
                                fits={"camera_above": {"slope": 0.82}}, extra={"n_renders": 45})
    p = tmp_path / "cal.json"
    pc.save_record(rec, p)
    back = pc.load_record(p)
    assert back["schema"] == pc.SCHEMA and back["fits"]["camera_above"]["slope"] == 0.82
    assert back["created"] and back["estimator"]["sha256"] == "ab" * 32


def test_regression_on_grid1_fixture_keeps_the_published_numbers():
    rows = [json.loads(l) for l in open(FIX, encoding="utf-8")]
    rep = pc.analyse(rows)
    cam = rep["fits"]["camera_above"]
    assert cam["n"] == 7 and cam["slope"] == pytest.approx(0.821, abs=0.002)
    assert rep["fits"]["head_bow"]["slope"] == pytest.approx(0.95, abs=0.01)
    # not a clean cut: true 40 deg is seen as elev40+bow0 but missed as elev30+bow10; all >= 45 are missed
    assert rep["detection"] == {"highest_detected": 40, "lowest_missed": 40, "clean_cut": False}
    # torso ratio: separated by camera elevation, barely moved by head bow
    t = rep["torso"]
    assert t["bow_spread_at_elev0"] <= 0.035
    assert t["by_elevation"]["0"] > t["by_elevation"]["25"] > t["by_elevation"]["50"]


def _row(v, e, b, y=0, raw=None, torso=None):
    return {"variant": v, "elev": e, "bow": b, "yaw": y, "pitch_true": pc.true_pitch(e, b, y),
            "pitch_raw": raw, "torso_ratio": torso}


def test_relative_torso_divides_by_the_variants_own_frontal_ratio():
    rows = [_row("a", 0, 0, raw=7, torso=0.80), _row("a", 30, 0, raw=30, torso=0.64),
            _row("b", 0, 0, raw=8, torso=1.00), _row("b", 30, 0, raw=31, torso=0.80)]
    rel = pc.relative_torso(rows)
    assert rel[1]["torso_rel"] == pytest.approx(0.8) and rel[3]["torso_rel"] == pytest.approx(0.8)
    assert pc.relative_torso([_row("c", 30, 0, torso=0.6)])[0]["torso_rel"] is None   # no frontal reference


def test_torso_threshold_separates_camera_above_from_head_bow():
    cam = [0.90, 0.88, 0.85, 0.80]          # relative ratio, elevation >= 20
    bow = [0.99, 1.01, 0.97, 1.02]          # elevation 0-5 with head bow
    t = pc.pick_torso_threshold(cam, bow)
    assert 0.90 < t["threshold"] < 0.97 and t["accuracy"] == 1.0
    acc = pc.torso_accuracy([0.86, 0.99], [1.0, 0.96], t["threshold"])
    assert acc["n"] == 4 and acc["correct"] == 3 and 0 < acc["ci95"][0] < 0.75 < acc["ci95"][1] <= 1


def test_prediction_residuals_use_slope_intercept_and_baseline():
    fit = {"slope": 0.8, "intercept": 0.0}
    rows = [_row("a", 0, 0, raw=7.0), _row("a", 25, 0, raw=27.0), _row("a", 40, 0, raw=None)]
    r = pc.prediction_residuals(fit, rows)
    assert r["n"] == 1 and r["mean"] == pytest.approx(0.0)


def test_clopper_pearson_matches_the_zero_error_rule_of_three_region():
    lo, hi = pc.clopper_pearson(29, 29)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 29), abs=1e-6)
    lo1, hi1 = pc.clopper_pearson(0, 29, one_sided=True)
    assert hi1 == pytest.approx(1 - 0.05 ** (1 / 29), abs=1e-6) and lo1 == 0.0


def test_axis_truth_equals_ray_truth_when_aimed_at_the_eyes():
    for e, b in [(0, 0), (30, 0), (10, 20)]:
        assert pc.true_pitch_axis(e, b, 0, dist=1.6, aim_drop=0.0) == pytest.approx(pc.true_pitch(e, b, 0), abs=1e-9)


def test_aiming_below_the_eyes_lowers_the_axis_pitch_by_the_off_axis_angle():
    # camera level, aimed 0.35 m below the eyes from 1.6 m: optical axis tilts down atan(0.35/1.6) = 12.34 deg,
    # so the face is seen along an axis that is 12.34 deg ABOVE the head plane... from the face's side the axis
    # points upward to the camera: axis pitch = +12.34
    assert pc.true_pitch_axis(0, 0, 0, dist=1.6, aim_drop=0.35) == pytest.approx(math.degrees(math.atan2(0.35, 1.6)), abs=1e-6)


def test_off_axis_angle_from_image_position_under_a_pinhole():
    # face centre 25% of the half-height above image centre with vfov 2*atan(0.5) -> atan(0.25*0.5)
    vf = 2 * math.degrees(math.atan(0.5))
    assert pc.off_axis_angle(0.5 - 0.125, vf) == pytest.approx(math.degrees(math.atan(0.125)), abs=1e-9)
    assert pc.off_axis_angle(0.5, vf) == 0.0


def test_calibration_curve_and_inverse_follow_a_saturating_estimator():
    true = np.repeat(np.arange(0, 41, 5.0), 3)
    meas = np.where(true <= 30, 0.88 * true, 0.88 * 30 + 0.5 * (true - 30))   # saturates above 30
    c = pc.calibration_curve(true, meas, edges=list(range(0, 46, 5)))
    assert pc.invert(c, 0.88 * 20) == pytest.approx(20, abs=1e-6)
    assert pc.invert(c, 0.88 * 30 + 0.5 * 8) == pytest.approx(38, abs=1e-6)   # a line would say 34.5
    assert pc.invert(c, 60.0) is None                                          # no extrapolation


def test_analyse_can_use_axis_truth():
    rows = [json.loads(l) for l in open(FIX, encoding="utf-8")]
    for r in rows:
        r["pitch_true_axis"] = pc.true_pitch_axis(r["elev"], r["bow"], r["yaw"], 1.6, 0.18)
    rep = pc.analyse(rows, truth="pitch_true_axis")
    assert rep["truth"] == "pitch_true_axis"
    assert rep["fits"]["camera_above"]["slope"] > 0.83   # the axis truth spans a narrower range than the ray


def test_ear_shoulder_ratio_needs_visible_ears_and_shoulders():
    lm = _lm()
    lm[7] = {"x": 0.47, "y": 0.18, "visibility": 0.9}; lm[8] = {"x": 0.53, "y": 0.18, "visibility": 0.9}
    assert pc.ear_shoulder_ratio(lm) == pytest.approx((0.30 - 0.18) / 0.34)
    lm[7]["visibility"] = 0.1
    assert pc.ear_shoulder_ratio(lm) is None


def test_dedupe_keeps_the_last_row_per_name():
    rows, dropped = pc.dedupe_last([{"f": "a", "v": 1}, {"f": "b", "v": 1}, {"f": "a", "v": 2}])
    assert dropped == 1 and {r["f"]: r["v"] for r in rows} == {"a": 2, "b": 1}


def test_ratios_are_taken_in_pixels_not_normalised_units():
    lm = _lm(sh_y=0.30, hip_y=0.60, sh_w=0.34)
    # 1024 x 1536 portrait: height 0.30*1536 over width 0.34*1024
    assert pc.torso_ratio(lm, size=(1024, 1536)) == pytest.approx(0.30 * 1536 / (0.34 * 1024))
    assert pc.torso_ratio(lm, size=(1024, 1536)) == pytest.approx(1.5 * pc.torso_ratio(lm))


def test_geometry_matches_independent_panel_values():
    # values computed independently by two panel reviewers (Astra, Fable), 2026-12-21
    assert pc.true_pitch(0, 30, 60) == pytest.approx(14.4775, abs=1e-4)
    assert pc.true_pitch_axis(20, 0, 0, dist=1.6, aim_drop=0.18) == pytest.approx(25.81, abs=0.01)
    assert pc.true_pitch_axis(40, 0, 0, dist=1.6, aim_drop=0.18) == pytest.approx(44.60, abs=0.01)
    assert pc.true_pitch_axis(0, 0, 0, dist=1.6, aim_drop=0.18) == pytest.approx(6.42, abs=0.01)


def test_relative_pairs_baseline_both_sides_so_lens_offsets_cancel():
    rows = []
    for v, off in (("l24", 17.7), ("l85", 5.1)):           # per-lens off-axis offset in truth and in reading
        for e in (0, 10, 20):
            rows.append({"variant": v, "elev": e, "bow": 0, "yaw": 0, "pitch_true_axis": e + off,
                         "pitch_raw": 6.0 + e + off})
    pairs = pc.relative_pairs(rows)
    assert np.allclose(sorted(pairs), sorted([(0.0, 0.0), (10.0, 10.0), (20.0, 20.0)] * 2))
    f = pc.fit_slope([a for a, _ in pairs], [b for _, b in pairs])
    assert f["slope"] == pytest.approx(1.0) and f["resid_sd"] == pytest.approx(0.0, abs=1e-9)


def test_ray_relative_removes_the_off_axis_term():
    # level camera aimed 0.35 m below the eyes from 1.6 m: axis pitch 12.34, ray pitch 0; the face sits
    # 12.34 deg above the optical axis. A face at the image centre (base) has no off-axis term.
    vf = 40.0
    off = math.degrees(math.atan2(0.35, 1.6))
    y = 0.5 - math.tan(math.radians(off)) / (2 * math.tan(math.radians(vf / 2)))
    assert pc.off_axis_angle(y, vf) == pytest.approx(off)
    assert pc.ray_relative(off, y, 0.5, vf) == pytest.approx(0.0, abs=1e-9)


def test_relative_pairs_reads_any_estimator_field():
    rows = [{"variant": "v", "elev": 0, "bow": 0, "yaw": 0, "pitch_true_axis": 12.0, "ov_pitch": 4.0, "pitch_raw": None},
            {"variant": "v", "elev": 30, "bow": 0, "yaw": 0, "pitch_true_axis": 40.0, "ov_pitch": 26.0, "pitch_raw": None}]
    assert pc.relative_pairs(rows) == []  # MediaPipe missed both
    pairs = pc.relative_pairs(rows, reading="ov_pitch")
    assert pairs == [(0.0, 0.0), (28.0, 22.0)]


def test_best_sign_picks_the_convention_with_smaller_error():
    assert pc.best_sign([-10, -20, -30], [10, 20, 30]) == -1
    assert pc.best_sign([11, 19, 31], [10, 20, 30]) == 1
    import pytest
    with pytest.raises(ValueError):
        pc.best_sign([], [])
