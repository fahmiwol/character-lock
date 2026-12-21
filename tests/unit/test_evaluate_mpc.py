"""Synthetic-row tests for the kal6 evaluator (scripts/proxy/evaluate_mpc.py)."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

_D = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "proxy")
sys.path.insert(0, _D)
_spec = importlib.util.spec_from_file_location("evaluate_mpc", os.path.join(_D, "evaluate_mpc.py"))
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def _variant(root, tag, rng, noise=1.0, miss_high=False, scene=None):
    d = root / tag
    d.mkdir()
    rows = []
    for e in (0, 10, 20, 30, 35, 40, 45, 60):
        for b in (0, 20):
            t = {"f": f"{tag}_{e}_{b}.png", "variant": tag, "elev": float(e), "bow": float(b), "yaw": 0.0, "hair": "long",
                 "pitch_true": float(e + b), "pitch_true_axis": 12.0 + e + b + 0.01 * e * e}
            if scene:
                t["scene"] = scene
            m = None if (miss_high and e >= 35) else 3.0 + 0.74 * (e + b) + (rng.normal(0, noise) if (e, b) != (0, 0) else 0.0)
            rows.append((t, {**t, "mpc_pitch": m}))
    (d / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t, _ in rows))
    (d / "measured_mpc.jsonl").write_text("".join(json.dumps(m) + "\n" for _, m in rows))
    return str(d)


def test_mpc_pass_fail_and_guards(tmp_path):
    rng = np.random.default_rng(3)
    tune = [_variant(tmp_path, f"tune{i}", rng) for i in range(10)]
    fz = em.freeze(tune, str(tmp_path / "b.json"), exclude=["x"], expect_n=10)
    assert abs(fz["mpc_fit_ray_rel"]["slope"] - 0.74) < 0.03
    good = [_variant(tmp_path, f"ok{i}", rng, scene="room" if i % 2 else None) for i in range(4)]
    res = em.evaluate(good, str(tmp_path / "b.json"), str(tmp_path / "e.json"), expect_n=4)
    assert res["C1"]["verdict"] == "LULUS" and res["C2"]["verdict"] == "LULUS"
    assert res["C2"]["room"]["n"] > 0 and res["C2"]["studio"]["n"] > 0
    assert res["C3"]["read"] == 4  # elevation 60, outside the tune range, reported not gated
    bad = [_variant(tmp_path, f"bad{i}", rng, noise=5.0, miss_high=True) for i in range(4)]
    res = em.evaluate(bad, str(tmp_path / "b.json"), str(tmp_path / "e2.json"), expect_n=4)
    assert res["C1"]["verdict"] == "GAGAL" and res["C2"]["verdict"] == "GAGAL"
    with pytest.raises(em.es.GuardError):
        em.evaluate(tune[:4], str(tmp_path / "b.json"), str(tmp_path / "e3.json"), expect_n=4)
    with pytest.raises(em.es.GuardError):
        em.freeze(tune[:9], str(tmp_path / "b2.json"), exclude=[], expect_n=10)


def _exact(root, tag, mean, sd, n=10):
    """One variant whose C2 residuals have exactly this mean and sd (frozen line slope 1, intercept 0)."""
    z = np.arange(n) - (n - 1) / 2
    z = z / z.std(ddof=1)
    d = root / tag
    d.mkdir()
    rows = [{"f": f"{tag}_0.png", "variant": tag, "elev": 0.0, "bow": 0.0, "yaw": 0.0, "hair": "none",
             "pitch_true": 0.0, "mpc_pitch": 0.0}]
    for i, e in enumerate(mean + sd * z):
        rows.append({"f": f"{tag}_{i + 1}.png", "variant": tag, "elev": float(i + 1), "bow": 0.0, "yaw": 0.0,
                     "hair": "none", "pitch_true": float(i + 1), "mpc_pitch": float(i + 1 + e)})
    (d / "truth.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "mpc_pitch"}) + "\n" for r in rows))
    (d / "measured_mpc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(d)


@pytest.mark.parametrize("mean,sd,verdict", [(1.4, 1.0, "LULUS"), (1.6, 1.0, "GAGAL"), (-1.6, 1.0, "GAGAL"),
                                             (0.0, 1.9, "LULUS"), (0.0, 2.1, "GAGAL")])
def test_c2_thresholds_at_the_boundary(tmp_path, mean, sd, verdict):
    frozen = tmp_path / "beku.json"
    frozen.write_text(json.dumps({"mpc_fit_ray_rel": {"slope": 1.0, "intercept": 0.0}, "tune_variants": ["tune"]}))
    res = em.evaluate([_exact(tmp_path, "v", mean, sd)], str(frozen), str(tmp_path / "e.json"), expect_n=1)
    assert res["C2"]["n"] == 10
    assert abs(res["C2"]["mean"] - mean) < 1e-9 and abs(res["C2"]["sd"] - sd) < 1e-9
    assert res["C2"]["verdict"] == verdict
