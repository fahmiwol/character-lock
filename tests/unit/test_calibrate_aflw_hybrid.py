"""Synthetic tests for the kal7 AFLW hybrid evaluator (scripts/calibrate_aflw_hybrid.py)."""
import importlib.util
import os

import numpy as np

_P = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "calibrate_aflw_hybrid.py")
_spec = importlib.util.spec_from_file_location("cah", _P)
cah = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cah)


def _rows(n=800, seed=0, mpc_noise=2.0, full_miss_above=0.0, mpc_miss=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = rng.uniform(-40, 40)
        # readings are sign-flipped vs gt (as on AFLW): camera above = gt < 0; the full reader misses steep above shots
        full = -(20 + 0.79 * g + rng.normal(0, 3)) if not (g < -25 and rng.random() < full_miss_above) else None
        mpc = -(5 + 0.74 * g + rng.normal(0, mpc_noise)) if rng.random() >= mpc_miss else None
        rows.append({"f": f"img{i:04d}.jpg", "gt": [g, rng.uniform(-20, 20), rng.uniform(-10, 10)], "full": full, "mpc": mpc})
    return rows


def test_hybrid_fills_full_misses_and_passes():
    rows = _rows(full_miss_above=0.5)
    fz = cah.freeze(rows)
    assert fz["full"]["sign"] == fz["mpc"]["sign"] == -1
    res = cah.evaluate(rows, fz)
    assert res["only_mpc_reads"] > 0 and res["hyb"]["by_source"]["mpc"] == res["only_mpc_reads"]
    assert res["M1"] == res["M2"] == res["M3"] == "LULUS" and res["amandemen"] == "LULUS"
    assert res["hyb"]["caught_rate_all_pos"] > res["full"]["caught_rate_all_pos"]


def test_noisy_crop_reader_fails_calibration():
    res = cah.evaluate(_rows(mpc_noise=9.0), cah.freeze(_rows(mpc_noise=9.0)))
    assert res["M2"] == "GAGAL" and res["amandemen"] == "TIDAK"


def test_crop_reader_with_poor_coverage_fails_m1():
    rows = _rows(mpc_miss=0.3)
    res = cah.evaluate(rows, cah.freeze(rows))
    assert res["M1"] == "GAGAL"


def test_split_is_deterministic_and_disjoint():
    rows = _rows(50)
    a, b = cah.split(rows)
    assert not {r["f"] for r in a} & {r["f"] for r in b} and len(a) + len(b) == 50
    assert cah.split(list(reversed(rows))) == (a, b)
