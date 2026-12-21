"""Pre-registered round kal5: GeoCalib camera tilt in the structured room scene (render_grid.py --scene room).

python scripts/proxy/evaluate_room.py <kal5 dirs...> --sign-from BEKU-OV.json [--mpc-frozen BEKU-MPC.json] --out EVALUASI.json

No tuning: the GeoCalib sign comes frozen from kal4. G1r/G2r are the gates; G4 and D are descriptive.
D (bow separation) uses MediaPipe-on-YuNet-crop readings (kal6 line) when measured_mpc.jsonl exists.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_second as es  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--sign-from", required=True)
    p.add_argument("--mpc-frozen")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    s = json.load(open(a.sign_from, encoding="utf-8"))["gc_sign"]
    rows = es.load(a.dirs, "measured2.jsonl")
    if any(r.get("elev") is None for r in rows):
        raise es.GuardError("rows without elevation")
    res = {"gc_sign": s, "variants": sorted({r["variant"] for r in rows}), "n": len(rows)}
    flat = [r for r in rows if r["yaw"] == 0 and r["bow"] == 0 and r.get("gc_pitch") is not None]
    err = [s * r["gc_pitch"] - r["cam_tilt_true"] for r in flat]
    g1 = es.stats(err)
    w5 = sum(abs(e) <= 5 for e in err)
    g1.update({"within5": w5, "within5_rate": w5 / len(err) if err else None,
               "verdict": es.verdict(err and g1["mae"] <= 3.0 and w5 / len(err) >= 0.80, len(err))})
    g1["by_elev"] = {str(e): es.stats([s * r["gc_pitch"] - r["cam_tilt_true"] for r in flat if r["elev"] == e])
                     for e in sorted({r["elev"] for r in flat})}
    res["G1r"] = g1
    ref = {(r["variant"], r["elev"]): r["gc_pitch"] for r in flat}
    d = [abs(r["gc_pitch"] - ref[(r["variant"], r["elev"])]) for r in rows
         if r["yaw"] == 0 and r["bow"] > 0 and r.get("gc_pitch") is not None and (r["variant"], r["elev"]) in ref]
    k = sum(x <= 2.0 for x in d)
    res["G2r"] = ({"n_pairs": len(d), "within2": k, "rate": k / len(d) if d else None, "median_abs": float(np.median(d)) if d else None,
                   "verdict": es.verdict(d and k / len(d) >= 0.80, len(d))} if g1["verdict"] == "LULUS"
                  else {"verdict": "TIDAK DINILAI", "reason": "G1r tidak lulus", "descriptive_n_pairs": len(d),
                        "descriptive_median_abs": float(np.median(d)) if d else None})
    yawed = [s * r["gc_pitch"] - r["cam_tilt_true"] for r in rows if r["yaw"] != 0 and r.get("gc_pitch") is not None]
    unc = [(abs(s * r["gc_pitch"] - r["cam_tilt_true"]), r.get("gc_pitch_unc")) for r in flat if r.get("gc_pitch_unc") is not None]
    res["G4"] = {"yaw30": es.stats(yawed),
                 "unc_vs_err_spearman": (float(np.corrcoef(np.argsort(np.argsort([u for _, u in unc])),
                                                          np.argsort(np.argsort([e for e, _ in unc])))[0, 1]) if len(unc) > 2 else None)}
    if a.mpc_frozen:
        fit = json.load(open(a.mpc_frozen, encoding="utf-8"))["mpc_fit_ray_rel"]
        mpc = {r["f"]: r for r in es.load(a.dirs, "measured_mpc.jsonl")}
        out = []
        for v in res["variants"]:
            vr = [r for r in rows if r["variant"] == v and r["yaw"] == 0]
            base = next((r for r in vr if r["elev"] == 0 and r["bow"] == 0), None)
            if base is None or mpc[base["f"]].get("mpc_pitch") is None or base.get("gc_pitch") is None:
                continue
            for r in vr:
                m = mpc[r["f"]].get("mpc_pitch")
                if m is None or r.get("gc_pitch") is None:
                    continue
                head_rel = (m - mpc[base["f"]]["mpc_pitch"] - fit["intercept"]) / fit["slope"]  # ray relative, incl. bow
                cam_rel = s * (r["gc_pitch"] - base["gc_pitch"])
                out.append({"elev": r["elev"], "bow": r["bow"], "bow_est": head_rel - cam_rel})
        res["D"] = {str(b): es.stats([o["bow_est"] - b for o in out if o["bow"] == b]) for b in sorted({o["bow"] for o in out})}
        res["D"]["note"] = "bow_est = MPC ray-relative head reading - GeoCalib relative camera tilt; stats are bow_est - true bow"
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("variants",)}, indent=1, default=str)[:3500])


if __name__ == "__main__":
    main()
