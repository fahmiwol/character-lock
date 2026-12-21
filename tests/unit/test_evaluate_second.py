"""Synthetic-row tests for the kal4 evaluator (scripts/proxy/evaluate_second.py): guards and verdict logic."""
import importlib.util
import json
import os

import numpy as np
import pytest

_P = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "proxy", "evaluate_second.py")
_spec = importlib.util.spec_from_file_location("evaluate_second", _P)
es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(es)


def _variant(root, tag, rng, slope=0.8, noise=1.0, gc_noise=1.0, hair="long", crop="yunet", drop_rows=0):
    d = root / tag
    d.mkdir()
    truth, meas = [], []
    for e in (0, 10, 20, 30, 35, 40, 45):
        for b in (0, 20):
            f = f"{tag}_e{e}_b{b}.png"
            axis = 12.0 + e + b + 0.01 * e * e  # lens-axis truth drifts from the ray with elevation (off-axis)
            cam = 12.0 + e
            t = {"f": f, "variant": tag, "elev": float(e), "bow": float(b), "yaw": 0.0, "hair": hair,
                 "pitch_true": float(e + b), "pitch_true_axis": axis}
            truth.append(t)
            ov = 5.0 + slope * (e + b) + (rng.normal(0, noise) if (e, b) != (0, 0) else 0.0)
            meas.append({**t, "cam_tilt_true": cam, "crop_src": crop, "ov_pitch": ov,
                         "gc_pitch": -cam + rng.normal(0, gc_noise)})
    (d / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truth))
    (d / "measured2.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meas[: len(meas) - drop_rows]))
    return str(d)


def _sets(tmp_path, **kw):
    rng = np.random.default_rng(1)
    tune = [_variant(tmp_path, f"tune{i}", rng) for i in range(10)]
    test = [_variant(tmp_path, f"test{i}", rng, **kw) for i in range(8)]
    return tune, test


def test_freeze_and_evaluate_pass_on_clean_synthetic_data(tmp_path):
    tune, test = _sets(tmp_path)
    fz = es.freeze(tune, str(tmp_path / "beku.json"), exclude=["test0"])
    assert fz["ov_truth_primary"] == "pitch_true"  # synthetic reading follows the ray, not the offset axis
    assert fz["gc_sign"] == -1
    res = es.evaluate(test, str(tmp_path / "beku.json"), str(tmp_path / "ev.json"))
    assert res["O1"]["verdict"] == "LULUS" and res["O2"]["verdict"] == "LULUS"
    assert res["G1"]["verdict"] == "LULUS" and res["G2"]["verdict"] == "LULUS"
    assert res["O2"]["n"] == 8 * 6  # frontal rows excluded, bow rows excluded


def test_evaluate_fails_when_test_readings_are_noisy(tmp_path):
    tune, test = _sets(tmp_path, noise=6.0, gc_noise=8.0)
    es.freeze(tune, str(tmp_path / "beku.json"), exclude=[])
    res = es.evaluate(test, str(tmp_path / "beku.json"), str(tmp_path / "ev.json"))
    assert res["O2"]["verdict"] == "GAGAL" and res["G1"]["verdict"] == "GAGAL"
    assert res["G2"]["verdict"] == "TIDAK DINILAI"


def test_pose_crops_do_not_count_for_primary_coverage(tmp_path):
    tune, test = _sets(tmp_path, crop="pose")
    es.freeze(tune, str(tmp_path / "beku.json"), exclude=[])
    res = es.evaluate(test, str(tmp_path / "beku.json"), str(tmp_path / "ev.json"))
    assert res["O1"]["yunet_read"] == 0 and res["O1"]["pose_crop_read"] == 24
    assert res["O2"]["verdict"] == "TIDAK BISA DINILAI"


def test_guards_stop_on_missing_rows_overlap_and_wrong_count(tmp_path):
    rng = np.random.default_rng(2)
    tune = [_variant(tmp_path, f"tune{i}", rng) for i in range(10)]
    with pytest.raises(es.GuardError):
        es.freeze(tune, str(tmp_path / "b.json"), exclude=["tune3"])
    with pytest.raises(es.GuardError):
        es.freeze(tune[:9], str(tmp_path / "b.json"), exclude=[])
    es.freeze(tune, str(tmp_path / "b.json"), exclude=[])
    with pytest.raises(es.GuardError):  # tune variants reused as test
        es.evaluate(tune[:8], str(tmp_path / "b.json"), str(tmp_path / "e.json"))
    short = _variant(tmp_path, "short", rng, drop_rows=1)
    with pytest.raises(es.GuardError):
        es.load([short], "measured2.jsonl")
    with pytest.raises(es.GuardError):
        es.load([str(tmp_path / "nope")], "measured2.jsonl")
