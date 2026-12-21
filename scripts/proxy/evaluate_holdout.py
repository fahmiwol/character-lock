"""Evaluate a pre-registered proxy calibration round on its sealed hold-out variants, exactly once.

Reads <dir>/measured.jsonl from measure_grid.py for every variant dir. Criteria (fixed before measuring):
  K1 camera-above line (axis truth, true <= --max-true, yaw 0, bow 0) fitted on tune variants; on hold-out
     |mean residual| <= --k1-mean and residual sd <= --k1-sd.
  K3 torso_rel and K4 ear_shoulder_rel: threshold picked on tune to separate elevation >= 20 (bow 0) from
     elevation 0-5 with bow 15-30; hold-out accuracy >= --k-acc (Clopper-Pearson reported).
Usage: python scripts/proxy/evaluate_holdout.py <variant_dir>... --holdout NAME [--holdout NAME] --out report.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402


def rel_feature(rows, key):
    ref = {r["variant"]: r[key] for r in rows if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0 and r.get(key)}
    return [{**r, key + "_rel": (r[key] / ref[r["variant"]]) if r.get(key) is not None and ref.get(r["variant"]) else None}
            for r in rows]


def split_classes(rows, feat):
    cam = [r[feat] for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r["elev"] >= 20 and r[feat] is not None]
    bow = [r[feat] for r in rows if r["yaw"] == 0 and r["elev"] <= 5 and r["bow"] >= 15 and r[feat] is not None]
    return cam, bow


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+"); p.add_argument("--holdout", action="append", required=True)
    p.add_argument("--out", required=True); p.add_argument("--max-true", type=float, default=35.0)
    p.add_argument("--k1-mean", type=float, default=2.0); p.add_argument("--k1-sd", type=float, default=3.0)
    p.add_argument("--k-acc", type=float, default=0.90)
    a = p.parse_args()
    rows = []
    for d in a.dirs:
        rows += [json.loads(l) for l in open(os.path.join(d, "measured.jsonl"), encoding="utf-8")]
    variants = sorted({r["variant"] for r in rows})
    missing = [h for h in a.holdout if h not in variants]
    if missing:
        sys.exit(f"hold-out variants not found: {missing}; have {variants}")
    tune = [r for r in rows if r["variant"] not in a.holdout]
    hold = [r for r in rows if r["variant"] in a.holdout]
    rep = {"tune_variants": sorted({r["variant"] for r in tune}), "holdout_variants": sorted(a.holdout)}

    def k1_rows(rs):
        base = {r["variant"]: r["pitch_raw"] for r in rs if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0
                and r["pitch_raw"] is not None}
        return [(r["pitch_true_axis"], r["pitch_raw"] - base[r["variant"]]) for r in rs
                if r["yaw"] == 0 and r["bow"] == 0 and r["pitch_raw"] is not None and r["variant"] in base
                and r["pitch_true_axis"] <= a.max_true]
    t = k1_rows(tune)
    fit = pc.fit_slope([x for x, _ in t], [y for _, y in t])
    hk = k1_rows(hold)
    rr = np.array([y - (fit["slope"] * x + fit["intercept"]) for x, y in hk if not (x == 0)])
    k1 = {"fit_tune": fit, "n_holdout": int(len(rr)), "mean": round(float(rr.mean()), 3) if len(rr) else None,
          "sd": round(float(rr.std(ddof=1)), 3) if len(rr) > 1 else None}
    k1["pass"] = bool(len(rr) > 1 and abs(k1["mean"]) <= a.k1_mean and k1["sd"] <= a.k1_sd)
    rep["K1"] = k1
    for kname, key in (("K3", "torso_ratio"), ("K4", "ear_shoulder")):
        tr = rel_feature(tune, key); hr = rel_feature(hold, key)
        cam_t, bow_t = split_classes(tr, key + "_rel"); cam_h, bow_h = split_classes(hr, key + "_rel")
        if len(cam_t) < 2 or len(bow_t) < 2 or not (cam_h or bow_h):
            rep[kname] = {"pass": False, "reason": "not enough measurable rows",
                          "n": [len(cam_t), len(bow_t), len(cam_h), len(bow_h)]}
            continue
        th = pc.pick_torso_threshold(cam_t, bow_t)
        acc = pc.torso_accuracy(cam_h, bow_h, th["threshold"])
        rep[kname] = {"tune": th, "holdout": acc, "pass": acc["accuracy"] >= a.k_acc}
    det = {}
    for v in variants:
        d = pc.detection_limit([r for r in rows if r["variant"] == v and r["yaw"] == 0])
        det[v] = d
    rep["K2_detection"] = det
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: (v if k != "K2_detection" else "...") for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
