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

YUNET = "face_detection_yunet_2023mar.onnx"
CROP_SCALE = 1.6  # square side / longer side of the YuNet box (chosen on the kal2 tune set: 1.6 sd 1.42, 2.2 sd 1.65)
CROP_PX = 512
YUNET_SCORE = 0.6


def crop_face(img, det, scale=CROP_SCALE, size=CROP_PX):
    """Fixed-rule square crop around the best YuNet face, edge-replicated where it leaves the image; or None."""
    import cv2
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or not len(faces):
        return None, None
    f = max(faces, key=lambda q: q[14])
    x, y, bw, bh = (float(v) for v in f[:4])
    side = scale * max(bw, bh)
    pad = int(side) + 1
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(x + bw / 2 - side / 2)) + pad, int(round(y + bh / 2 - side / 2)) + pad
    s = int(round(side))
    return cv2.resize(big[y0:y0 + s, x0:x0 + s], (size, size)), {"score": round(float(f[14]), 4), "side_px": round(side, 1),
                                                                 "cx": round(x + bw / 2, 1), "cy": round(y + bh / 2, 1)}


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
