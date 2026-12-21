"""Confirmation round: apply a FROZEN calibration line to new proxy variants (axis truth) and test the off-axis
correction that recovers the eye->camera ray (K5). Prints a JSON report; pass/fail rules come from the args.

Usage: python scripts/proxy/evaluate_confirm.py <variant_dir>... --frozen BEKU-K1.json --out report.json
       [--max-true 30] [--mean 1.5] [--sd 2.0]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402


def summary(res, mean_max, sd_max):
    res = np.asarray(res, float)
    if len(res) < 2:
        return {"n": int(len(res)), "pass": False, "reason": "fewer than 2 rows"}
    m, s = float(res.mean()), float(res.std(ddof=1))
    return {"n": int(len(res)), "mean": round(m, 3), "sd": round(s, 3), "max_abs": round(float(np.abs(res).max()), 3),
            "pass": abs(m) <= mean_max and s <= sd_max}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+"); p.add_argument("--frozen", required=True); p.add_argument("--out", required=True)
    p.add_argument("--max-true", type=float, default=30.0)
    p.add_argument("--mean", type=float, default=1.5); p.add_argument("--sd", type=float, default=2.0)
    a = p.parse_args()
    fit = json.load(open(a.frozen, encoding="utf-8"))["frozen_fit_axis_rel"]
    rows = [json.loads(l) for d in a.dirs for l in open(os.path.join(d, "measured.jsonl"), encoding="utf-8")]
    sel = lambda r: r["yaw"] == 0 and r["bow"] == 0
    k1 = [y - (fit["slope"] * x + fit["intercept"])
          for x, y in pc.relative_pairs(rows, "pitch_true_axis", where=sel) if 0 < x <= a.max_true]
    base = {r["variant"]: r for r in rows if r["elev"] == 0 and r["bow"] == 0 and r["yaw"] == 0
            and r.get("pitch_raw") is not None and r.get("nose_y") is not None}
    k5 = []
    for r in rows:
        b = base.get(r["variant"])
        if not b or not sel(r) or r.get("pitch_raw") is None or r.get("nose_y") is None or r is b:
            continue
        true_rel = r["pitch_true"] - b["pitch_true"]
        if not 0 < true_rel <= a.max_true:
            continue
        est = pc.ray_relative(r["pitch_raw"] - b["pitch_raw"], r["nose_y"], b["nose_y"], r["vfov_deg"])
        k5.append(est - true_rel)
    det = {v: pc.detection_limit([r for r in rows if r["variant"] == v and r["yaw"] == 0 and r["bow"] == 0])
           for v in sorted({r["variant"] for r in rows})}
    rep = {"frozen": fit, "K1_prime": summary(k1, a.mean, a.sd), "K5_ray": summary(k5, a.mean, a.sd), "K2_detection": det}
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
