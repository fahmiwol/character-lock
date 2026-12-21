"""Calibrate the head-pose estimator (MediaPipe Face Landmarker matrix) against AFLW2000-3D ground truth.

Question: does the estimator under-read pitch on one side (camera above vs below)? If so, what raw relative
reading corresponds to a true 15 deg tilt, so the 'atas' cell threshold can be amended with evidence.

Usage: python scripts/calibrate_pitch.py <data_dir> <face_landmarker.task> <out.json>
Only reads .jpg/.mat; never runs code from the dataset.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from character_lock.headpose import HeadPose  # noqa: E402


def main(data_dir, model, out):
    hp = HeadPose(model)
    rows = []
    for jpg in sorted(glob.glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)):
        mat = jpg[:-4] + ".mat"
        if not os.path.exists(mat):
            continue
        p = loadmat(mat)["Pose_Para"][0]
        gt_pitch, gt_yaw, gt_roll = np.degrees(p[:3])
        img = cv2.imread(jpg)
        poses = hp.poses(img) if img is not None else []
        if len(poses) != 1:
            rows.append({"f": os.path.basename(jpg), "gt": [float(gt_pitch), float(gt_yaw), float(gt_roll)],
                         "est": None, "n_faces": len(poses)})
            continue
        rows.append({"f": os.path.basename(jpg), "gt": [float(gt_pitch), float(gt_yaw), float(gt_roll)],
                     "est": list(poses[0])})
    ok = [r for r in rows if r["est"] is not None]
    sel = [r for r in ok if abs(r["gt"][1]) < 25 and abs(r["gt"][2]) < 20 and abs(r["gt"][0]) < 60]
    g = np.array([r["gt"][0] for r in sel])
    e = np.array([r["est"][0] for r in sel])
    sign = float(np.sign(np.corrcoef(g, e)[0, 1]))
    g = g * sign  # put ground truth in the estimator's sign convention
    near0 = np.abs(g) < 5
    base = float(np.median(e[near0]))
    rel = e - base
    res = {"n_total": len(rows), "n_detected": len(ok), "n_used": len(sel), "sign_flip": sign,
           "baseline_raw_at_gt0": base, "corr": float(np.corrcoef(g, rel)[0, 1])}
    for side, m in (("positive", g > 3), ("negative", g < -3)):
        a, b = np.polyfit(g[m], rel[m], 1)
        resid = rel[m] - (a * g[m] + b)
        res[side] = {"n": int(m.sum()), "slope": float(a), "intercept": float(b),
                     "resid_sd": float(np.std(resid)),
                     "raw_rel_at_true_15": float(a * 15 + b), "raw_rel_at_true_25": float(a * 25 + b)}
        bins = {}
        for lo in range(0, 60, 10):
            mm = m & (np.abs(g) >= lo) & (np.abs(g) < lo + 10)
            if mm.sum() >= 5:
                bins[f"{lo}-{lo+10}"] = {"n": int(mm.sum()), "median_true": float(np.median(g[mm])),
                                         "median_rel_est": float(np.median(rel[mm]))}
        res[side]["bins"] = bins
    json.dump({"ringkas": res, "baris": rows}, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
