"""Pre-registered round kal4: second estimators (OpenVINO head pose, GeoCalib camera tilt).

freeze:   python scripts/proxy/evaluate_second.py freeze <tune dirs...> --out BEKU-OV.json
evaluate: python scripts/proxy/evaluate_second.py evaluate <test dirs...> --frozen BEKU-OV.json --out EVALUASI.json

Reads <dir>/measured2.jsonl (measure_second.py) and, for the MediaPipe comparison, <dir>/measured.jsonl.
Criteria are fixed in the round's PRA-DAFTAR.md; this script computes them once and does not tune anything on the
test set.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402

HIGH_ELEVS = (35.0, 40.0, 45.0)
MAX_ELEV = 45.0


def load(dirs, name):
    rows = []
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    return rows


def flat(r):
    return r["yaw"] == 0 and r["bow"] == 0 and r["elev"] <= MAX_ELEV


def stats(v):
    a = np.asarray(v, float)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3),
            "sd": round(float(a.std(ddof=1)), 3) if len(a) > 1 else 0.0,
            "mae": round(float(np.abs(a).mean()), 3), "max_abs": round(float(np.abs(a).max()), 3)}


def freeze(dirs, out):
    rows = load(dirs, "measured2.jsonl")
    pairs = pc.relative_pairs(rows, where=flat, reading="ov_pitch")
    fit = pc.fit_slope([t for t, _ in pairs], [m for _, m in pairs])
    cam = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("gc_pitch") is not None]
    sign = pc.best_sign([r["gc_pitch"] for r in cam], [r["cam_tilt_true"] for r in cam])
    gc_err = [sign * r["gc_pitch"] - r["cam_tilt_true"] for r in cam]
    rec = {"ov_fit_axis_rel": fit, "gc_sign": sign, "gc_tune_error": stats(gc_err),
           "tune_variants": sorted({r["variant"] for r in rows}), "n_tune_renders": len(rows)}
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec, indent=1))


def evaluate(dirs, frozen, out):
    fz = json.load(open(frozen, encoding="utf-8"))
    a, b, s = fz["ov_fit_axis_rel"]["slope"], fz["ov_fit_axis_rel"]["intercept"], fz["gc_sign"]
    rows = load(dirs, "measured2.jsonl")
    mp = {r["f"]: r for r in load(dirs, "measured.jsonl")}
    res = {"frozen": fz, "test_variants": sorted({r["variant"] for r in rows}), "n_test_renders": len(rows)}

    no_base = sorted({r["variant"] for r in rows} - {r["variant"] for r in rows
                      if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get("ov_pitch") is not None})
    res["excluded_no_frontal_reading"] = no_base

    # O1 coverage at high elevation, long hair
    hi = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("hair") == "long" and r["elev"] in HIGH_ELEVS]
    k_ov = sum(r.get("ov_pitch") is not None for r in hi)
    k_mp = sum((mp.get(r["f"]) or {}).get("pitch_raw") is not None for r in hi)
    n = len(hi)
    res["O1"] = {"n": n, "openvino_read": k_ov, "rate": round(k_ov / n, 4) if n else None,
                 "cp95": pc.clopper_pearson(k_ov, n) if n else None, "mediapipe_read": k_mp,
                 "by_elev": {str(e): [sum(r.get("ov_pitch") is not None for r in hi if r["elev"] == e),
                                     sum(1 for r in hi if r["elev"] == e)] for e in HIGH_ELEVS},
                 "pass": bool(n and k_ov / n >= 0.80)}

    # O2 accuracy with the frozen line; O3 split by crop source
    base = {r["variant"]: (r["ov_pitch"], r["pitch_true_axis"]) for r in rows
            if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get("ov_pitch") is not None}
    resid, by_src = [], {}
    for r in rows:
        if not flat(r) or r.get("ov_pitch") is None or r["variant"] not in base:
            continue
        true_rel = r["pitch_true_axis"] - base[r["variant"]][1]
        pred = (r["ov_pitch"] - base[r["variant"]][0] - b) / a
        e = pred - true_rel
        resid.append(e)
        by_src.setdefault(r["crop_src"], []).append(e)
    o2 = stats(resid)
    o2["pass"] = bool(o2["n"] and abs(o2["mean"]) <= 2.0 and o2["sd"] <= 3.0)
    res["O2"] = o2
    res["O3"] = {k: {**stats(v), "usable_for_gate": bool(len(v) >= 5 and stats(v)["sd"] <= 4.0)} for k, v in by_src.items()}

    # G1 GeoCalib absolute camera tilt, G2 bow independence
    cam = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("gc_pitch") is not None]
    err = [s * r["gc_pitch"] - r["cam_tilt_true"] for r in cam]
    g1 = stats(err)
    within = sum(abs(e) <= 5.0 for e in err)
    g1.update({"within5": within, "within5_rate": round(within / len(err), 4) if err else None,
               "pass": bool(err and g1["mae"] <= 3.0 and within / len(err) >= 0.80)})
    res["G1"] = g1
    if g1["pass"]:
        flat_gc = {(r["variant"], r["elev"]): r["gc_pitch"] for r in cam}
        d = [abs(r["gc_pitch"] - flat_gc[(r["variant"], r["elev"])]) for r in rows
             if r["yaw"] == 0 and r["bow"] > 0 and r.get("gc_pitch") is not None and (r["variant"], r["elev"]) in flat_gc]
        k = sum(x <= 2.0 for x in d)
        res["G2"] = {"n_pairs": len(d), "within2": k, "rate": round(k / len(d), 4) if d else None,
                     "pass": bool(d and k / len(d) >= 0.80)}
    else:
        res["G2"] = {"not_assessed": "G1 failed (pre-registered: G2 only when G1 passes)"}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "evaluate"])
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--frozen")
    a = p.parse_args()
    if a.mode == "freeze":
        freeze(a.dirs, a.out)
    else:
        if not a.frozen:
            p.error("evaluate needs --frozen")
        evaluate(a.dirs, a.frozen, a.out)


if __name__ == "__main__":
    main()
