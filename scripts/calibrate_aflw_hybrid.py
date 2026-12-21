"""Round kal7: full-image landmarker vs YuNet-crop reader (MPC) vs hybrid on AFLW2000-3D, split A (tune) / B (test).

measure:  python scripts/calibrate_aflw_hybrid.py measure <AFLW2000 dir> <models dir> <rows.jsonl>
freeze:   python scripts/calibrate_aflw_hybrid.py freeze <rows.jsonl> <BEKU.json>
evaluate: python scripts/calibrate_aflw_hybrid.py evaluate <rows.jsonl> <BEKU.json> <EVALUASI.json>

Filter from labels only: |yaw| < 25, |roll| < 20, |pitch| < 60. Split: files sorted by name, even index = A, odd = B.
Per reader on A: sign, baseline = median reading at |gt| < 5, positive-side line (gt > 3) -> raw relative band
equivalent to a true 15 deg. On B: truth "atas" = gt >= 15, "clearly not atas" = gt <= 5.
Only reads .jpg/.mat from the dataset; never runs code from it.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

READERS = ("full", "mpc", "hyb")
TRUE_BAND = 15.0


def keep(r):
    p, y, ro = r["gt"]
    return abs(y) < 25 and abs(ro) < 20 and abs(p) < 60


def split(rows):
    rows = sorted(rows, key=lambda r: r["f"])
    return [r for i, r in enumerate(rows) if i % 2 == 0], [r for i, r in enumerate(rows) if i % 2 == 1]


def reading(r, reader):
    """(value, source) for a reader; hybrid = full if exactly one full-image face, else mpc."""
    if reader == "hyb":
        if r.get("full") is not None:
            return r["full"], "full"
        return (r["mpc"], "mpc") if r.get("mpc") is not None else (None, None)
    return r.get(reader), reader


def fit_reader(rows, src):
    """Calibrate one source on tune rows: sign, baseline, positive-side line, band (raw rel at true 15 deg)."""
    pts = [(r["gt"][0], r[src]) for r in rows if r.get(src) is not None]
    g = np.array([p for p, _ in pts]); e = np.array([v for _, v in pts])
    sign = float(np.sign(np.corrcoef(g, e)[0, 1]))
    g = g * sign
    base = float(np.median(e[np.abs(g) < 5]))
    rel = e - base
    m = g > 3
    a, b = np.polyfit(g[m], rel[m], 1)
    resid = rel[m] - (a * g[m] + b)
    return {"n": int(len(pts)), "sign": sign, "baseline": base, "slope_pos": float(a), "intercept_pos": float(b),
            "resid_sd_pos_raw": float(np.std(resid, ddof=2)), "resid_sd_pos_true": float(np.std(resid, ddof=2) / a),
            "band_raw_rel_true15": float(a * TRUE_BAND + b)}


def freeze(rows):
    a, _ = split([r for r in rows if keep(r)])
    return {"split": "sorted by file name; even index = A (tune)", "n_A": len(a),
            "full": fit_reader(a, "full"), "mpc": fit_reader(a, "mpc")}


def evaluate(rows, fz):
    _, b = split([r for r in rows if keep(r)])
    if fz["full"]["sign"] != fz["mpc"]["sign"]:
        raise ValueError("readers disagree on the pitch sign; the 'atas' rule would differ per source")
    sg = fz["full"]["sign"]  # truth convention: gt * sg > 0 = camera above in the estimators' sign
    res = {"n_B": len(b)}
    for reader in READERS:
        read = [(r, *reading(r, reader)) for r in b]
        got = [(r, v, s) for r, v, s in read if v is not None]
        pos = [x for x in got if x[0]["gt"][0] * sg >= 15]
        neg = [x for x in got if x[0]["gt"][0] * sg <= 5]
        atas = lambda x: (x[1] - fz[x[2]]["baseline"]) > fz[x[2]]["band_raw_rel_true15"]
        pos_all = [r for r in b if r["gt"][0] * sg >= 15]
        res[reader] = {"read": len(got), "read_rate": len(got) / len(b),
                       "caught": sum(atas(x) for x in pos), "n_pos_read": len(pos), "n_pos_all": len(pos_all),
                       "caught_rate_all_pos": sum(atas(x) for x in pos) / len(pos_all) if pos_all else None,
                       "false_above": sum(atas(x) for x in neg), "n_neg_read": len(neg),
                       "false_above_rate": sum(atas(x) for x in neg) / len(neg) if neg else None,
                       "by_source": {s: sum(1 for x in got if x[2] == s) for s in ("full", "mpc")}}
        if reader != "hyb":
            res[reader]["calib_B"] = fit_reader(b, reader) if len(got) > 10 else None
    full, mpc, hyb = res["full"], res["mpc"], res["hyb"]
    m1 = hyb["read"] >= full["read"] and mpc["read_rate"] >= full["read_rate"] - 0.02
    m2 = mpc["calib_B"]["resid_sd_pos_true"] <= full["calib_B"]["resid_sd_pos_true"] + 0.5
    m3 = (hyb["caught_rate_all_pos"] >= full["caught_rate_all_pos"] - 0.03
          and hyb["false_above_rate"] <= full["false_above_rate"] + 0.03)
    res["M1"], res["M2"], res["M3"] = ("LULUS" if m1 else "GAGAL"), ("LULUS" if m2 else "GAGAL"), ("LULUS" if m3 else "GAGAL")
    res["only_mpc_reads"] = sum(1 for r in b if r.get("full") is None and r.get("mpc") is not None)
    res["amandemen"] = "LULUS" if (m1 and m2 and m3) else "TIDAK"
    return res


def measure(data_dir, models, out):
    import cv2
    from scipy.io import loadmat
    from character_lock.headpose import YUNET_MODEL, CropHeadPose, HeadPose
    full = HeadPose(os.path.join(models, "face_landmarker.task"))
    crop = CropHeadPose(os.path.join(models, "face_landmarker.task"), os.path.join(models, YUNET_MODEL))
    with open(out, "w", encoding="utf-8") as fh:
        for jpg in sorted(glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)):
            mat = jpg[:-4] + ".mat"
            if not os.path.exists(mat):
                continue
            gt = [float(v) for v in np.degrees(loadmat(mat)["Pose_Para"][0][:3])]
            img = cv2.imread(jpg)
            if img is None:
                raise SystemExit(f"unreadable {jpg}")
            fp, cp = full.poses(img), crop.poses(img)
            fh.write(json.dumps({"f": os.path.basename(jpg), "gt": gt, "full": fp[0][0] if len(fp) == 1 else None,
                                 "n_full": len(fp), "mpc": cp[0][0] if cp else None}) + "\n")


def main():
    mode = sys.argv[1]
    if mode == "measure":
        measure(*sys.argv[2:5])
    elif mode == "freeze":
        rows = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
        fz = freeze(rows)
        json.dump(fz, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
        print(json.dumps(fz, indent=1))
    elif mode == "evaluate":
        rows = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
        res = evaluate(rows, json.load(open(sys.argv[3], encoding="utf-8")))
        json.dump(res, open(sys.argv[4], "w", encoding="utf-8"), indent=1)
        print(json.dumps(res, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
