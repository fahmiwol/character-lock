"""MediaPipe Face Landmarker on a YuNet face crop ("MPC"); writes <dir>/measured_mpc.jsonl (one row per render).

Why: on long-haired proxies above ~30 deg camera elevation the Face Landmarker's own face detector stops finding the
face (kal4: 1/14 at 35-45 deg) while YuNet still finds it (14/14). Feeding the landmarker a fixed square crop around
the YuNet box restores the reading. A crop hides where the face sits in the frame, so the reading follows the
eye->camera RAY, not the lens axis (tune set kal2: ray sd 1.42 deg vs axis 1.81 deg).

Usage: python scripts/proxy/measure_mp_crop.py <render_dir> [...] --models <dir with face_landmarker.task and
       face_detection_yunet_2023mar.onnx>
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402

from character_lock.headpose import CROP_SCALE, YUNET_MODEL as YUNET, YUNET_SCORE, crop_face_yunet as crop_face  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--models", required=True)
    a = p.parse_args()
    import cv2
    from character_lock.headpose import HeadPose
    hp = HeadPose(os.path.join(a.models, "face_landmarker.task"))
    det = cv2.FaceDetectorYN.create(os.path.join(a.models, YUNET), "", (320, 320), YUNET_SCORE, 0.3, 5000)
    for d in a.dirs:
        truth, _ = pc.dedupe_last([json.loads(l) for l in open(os.path.join(d, "truth.jsonl"), encoding="utf-8")])
        rows = []
        for t in truth:
            img = cv2.imread(os.path.join(d, t["f"]))
            if img is None:
                raise SystemExit(f"unreadable render {t['f']} in {d}")
            crop, box = crop_face(img, det)
            ps = hp.poses(crop) if crop is not None else []
            rows.append({**t, "mpc_pitch": round(ps[0][0], 3) if ps else None, "mpc_yaw": round(ps[0][1], 3) if ps else None,
                         "yunet": box, "crop_scale": CROP_SCALE})
        with open(os.path.join(d, "measured_mpc.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"{os.path.basename(os.path.normpath(d))}: {len(rows)} renders measured", flush=True)


if __name__ == "__main__":
    main()
