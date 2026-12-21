"""Measure proxy renders (from render_grid.py) with the head-pose estimator and Pose Landmarker, then fit the
calibration per variant and pooled. Writes <dir>/measured.jsonl and <dir>/calibration.json (versioned record).

Usage: python scripts/proxy/measure_grid.py <render_dir> [<render_dir> ...] --models <dir with face_landmarker.task
       and pose_landmarker_full.task> [--holdout 0.3] [--seed 0] [--asset-sha256 HEX]
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_dir(d, hp, pose):
    import cv2
    import mediapipe as mp
    rows = []
    truth, dropped = pc.dedupe_last([json.loads(l) for l in open(os.path.join(d, "truth.jsonl"), encoding="utf-8")])
    if dropped:
        print(f"warning: {d}: {dropped} duplicate truth rows (re-render); kept the last of each", file=sys.stderr)
    for t in truth:
        img = cv2.imread(os.path.join(d, t["f"]))
        if img is None:
            continue
        ps = hp.poses(img)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pr = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy()))
        if "pitch_true_axis" not in t:  # renders made before the field existed used the default aim
            t["pitch_true_axis"] = round(pc.true_pitch_axis(t["elev"], t["bow"], t["yaw"], t["dist"], t.get("aim_drop", 0.35)), 3)
        rows.append({**t, "pitch_raw": round(ps[0][0], 3) if ps else None, "yaw_raw": round(ps[0][1], 3) if ps else None,
                     "n_faces": len(ps), "img_wh": [img.shape[1], img.shape[0]],
                     "nose_y": (round(float(pr.pose_landmarks[0][0].y), 5) if pr.pose_landmarks else None),
                     "torso_ratio": pc.torso_ratio(pr.pose_landmarks[0] if pr.pose_landmarks else None, size=(img.shape[1], img.shape[0])),
                     "ear_shoulder": pc.ear_shoulder_ratio(pr.pose_landmarks[0] if pr.pose_landmarks else None, size=(img.shape[1], img.shape[0])),
                     "vfov_deg": round(2 * __import__("math").degrees(__import__("math").atan(t.get("sensor_height", 24.0) / 2 / t["lens"])), 3)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+"); p.add_argument("--models", required=True)
    p.add_argument("--holdout", type=float, default=0.3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--asset-sha256", default=None)
    a = p.parse_args()
    from mediapipe.tasks.python import BaseOptions, vision
    from character_lock.headpose import HeadPose
    face_model = os.path.join(a.models, "face_landmarker.task")
    hp = HeadPose(face_model)
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(a.models, "pose_landmarker_full.task")), num_poses=1))
    allrows = []
    for d in a.dirs:
        rows = measure_dir(d, hp, pose)
        with open(os.path.join(d, "measured.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        allrows += rows
    report = {"variants": {}}
    for v in sorted({r["variant"] for r in allrows}):
        try:
            report["variants"][v] = pc.analyse([r for r in allrows if r["variant"] == v])
        except ValueError as e:
            report["variants"][v] = {"error": str(e)}
    # pooled fit on relative pitch, per-variant baseline; tune/hold-out split by render key
    rel = []
    for v, rep in report["variants"].items():
        if "baseline_raw" not in rep:
            continue
        for r in allrows:
            if r["variant"] == v and r["yaw"] == 0 and r["bow"] == 0 and r["pitch_raw"] is not None:
                rel.append((r["f"], r["pitch_true"], r["pitch_raw"] - rep["baseline_raw"]))
    tune, hold = pc.split_holdout([k for k, _, _ in rel], frac=a.holdout, seed=a.seed)
    sel = lambda ks: [(t, m) for k, t, m in rel if k in set(ks)]
    for name, ks in (("tune", tune), ("holdout", hold)):
        s = sel(ks)
        if len(s) >= 3:
            report[f"camera_above_{name}"] = pc.fit_slope([t for t, _ in s], [m for _, m in s])
    rec = pc.calibration_record("mediapipe-face-landmarker", sha256(face_model),
                                {"asset": "blender-human-base-meshes", "sha256": a.asset_sha256,
                                 "variants": sorted(report["variants"])}, report,
                                extra={"n_renders": len(allrows), "holdout_frac": a.holdout, "seed": a.seed,
                                       "mediapipe": __import__("mediapipe").__version__, "python": sys.version.split()[0]})
    out = os.path.join(a.dirs[0], "calibration.json")
    pc.save_record(rec, out)
    print(json.dumps({k: v for k, v in report.items() if k != "variants"}, indent=1))
    for v, rep in report["variants"].items():
        print(v, json.dumps({k: rep.get(k) for k in ("fits", "detection", "torso")}))
    print("wrote", out)


if __name__ == "__main__":
    main()
