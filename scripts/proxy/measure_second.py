"""Measure proxy renders with two second estimators and write <dir>/measured2.jsonl (one row per render).

1. OpenVINO head-pose-estimation-adas-0001 (Apache-2.0): head yaw/pitch/roll from a 60x60 face crop.
   Crop source, in order: YuNet face box (crop_src "yunet"), else Pose Landmarker head landmarks 0-10
   (crop_src "pose"), else no reading. The crop rule is fixed here so a calibration fitted on one set applies
   unchanged to another.
2. GeoCalib (code Apache-2.0, weights CC BY 4.0): camera roll/pitch to gravity and vertical field of view from
   the whole image. It needs no face, so it reads camera tilt where the face estimators stop, and it does not
   move when only the head bows, which is what separates "camera above" from "head bowed".

Usage: python scripts/proxy/measure_second.py <render_dir> [...] --models <dir with face_detection_yunet_2023mar.onnx
       and pose_landmarker_full.task> --hpe <head-pose-estimation-adas-0001.xml> --geocalib <weights .tar>
"""
import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from character_lock import proxycal as pc  # noqa: E402

YUNET = "face_detection_yunet_2023mar.onnx"
HEAD_LANDMARKS = range(0, 11)  # nose, eyes, ears, mouth in the Pose Landmarker topology
CROP_SCALE_YUNET = 1.3  # side of the square crop / longer side of the YuNet box
CROP_SCALE_POSE = 1.9  # side of the square crop / longer extent of the head landmarks


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def square_crop(img, cx, cy, side):
    """Square crop centred on (cx, cy), padded with edge pixels where it leaves the image."""
    import cv2
    h, w = img.shape[:2]
    half = int(round(side / 2))
    x0, y0, x1, y1 = int(round(cx)) - half, int(round(cy)) - half, int(round(cx)) + half, int(round(cy)) + half
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return img[y0:y1, x0:x1]


def face_crop(img, det, pose_landmarks):
    """Return (crop, source) under the fixed rule, or (None, None)."""
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is not None and len(faces):
        x, y, bw, bh = max(faces, key=lambda f: f[14])[:4]
        return square_crop(img, x + bw / 2, y + bh / 2, CROP_SCALE_YUNET * max(bw, bh)), "yunet"
    if pose_landmarks:
        pts = [(pose_landmarks[i].x * w, pose_landmarks[i].y * h) for i in HEAD_LANDMARKS]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ext = max(max(xs) - min(xs), max(ys) - min(ys))
        if ext > 4:
            return square_crop(img, (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, CROP_SCALE_POSE * ext), "pose"
    return None, None


class OpenVinoHeadPose:
    def __init__(self, xml):
        import openvino as ov
        self.model = ov.Core().compile_model(xml, "CPU")
        self.outs = {o.get_any_name(): o for o in self.model.outputs}

    def __call__(self, crop):
        import cv2
        import numpy as np
        x = cv2.resize(crop, (60, 60)).transpose(2, 0, 1)[None].astype(np.float32)  # BGR, NCHW
        r = self.model(x)
        g = lambda n: float(np.asarray(r[self.outs[n]]).ravel()[0])
        return g("angle_y_fc"), g("angle_p_fc"), g("angle_r_fc")


class GeoCalibCamera:
    def __init__(self, weights):
        import torch
        from geocalib import GeoCalib
        torch.set_grad_enabled(False)
        self.model = GeoCalib(weights=weights)

    def __call__(self, path):
        img = self.model.load_image(path)
        res = self.model.calibrate(img)
        roll, pitch = (math.degrees(float(v)) for v in res["gravity"].rp.ravel()[:2])
        unc = lambda k: (math.degrees(float(res[k].ravel()[0])) if k in res else None)
        return {"gc_roll": round(roll, 3), "gc_pitch": round(pitch, 3),
                "gc_vfov": round(math.degrees(float(res["camera"].vfov.ravel()[0])), 3),
                "gc_pitch_unc": unc("pitch_uncertainty"), "gc_roll_unc": unc("roll_uncertainty")}


def measure_dir(d, det, pose, hpe, gc):
    import cv2
    import mediapipe as mp
    truth, dropped = pc.dedupe_last([json.loads(l) for l in open(os.path.join(d, "truth.jsonl"), encoding="utf-8")])
    if dropped:
        print(f"warning: {d}: {dropped} duplicate truth rows; kept the last of each", file=sys.stderr)
    rows = []
    for t in truth:
        path = os.path.join(d, t["f"])
        img = cv2.imread(path)
        if img is None:
            continue
        pr = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()))
        crop, src = face_crop(img, det, pr.pose_landmarks[0] if pr.pose_landmarks else None)
        ov = hpe(crop) if crop is not None else (None, None, None)
        cam_tilt = pc.true_pitch_axis(t["elev"], 0.0, t["yaw"], t["dist"], t.get("aim_drop", 0.35))
        rows.append({"f": t["f"], "variant": t["variant"], "elev": t["elev"], "bow": t["bow"], "yaw": t["yaw"],
                     "hair": t.get("hair"), "body": t.get("body"), "lens": t["lens"], "dist": t["dist"],
                     "aim_drop": t.get("aim_drop", 0.35), "sensor_height": t.get("sensor_height", 24.0),
                     "pitch_true": t.get("pitch_true"),
                     "pitch_true_axis": t.get("pitch_true_axis", round(pc.true_pitch_axis(
                         t["elev"], t["bow"], t["yaw"], t["dist"], t.get("aim_drop", 0.35)), 3)),
                     "cam_tilt_true": round(cam_tilt, 3), "crop_src": src,
                     "ov_yaw": None if ov[0] is None else round(ov[0], 3),
                     "ov_pitch": None if ov[1] is None else round(ov[1], 3),
                     "ov_roll": None if ov[2] is None else round(ov[2], 3),
                     **gc(path)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--models", required=True)
    p.add_argument("--hpe", required=True)
    p.add_argument("--geocalib", required=True)
    a = p.parse_args()
    import cv2
    from mediapipe.tasks.python import BaseOptions, vision
    det = cv2.FaceDetectorYN.create(os.path.join(a.models, YUNET), "", (320, 320), 0.6, 0.3, 5000)
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(a.models, "pose_landmarker_full.task")), num_poses=1))
    hpe, gc = OpenVinoHeadPose(a.hpe), GeoCalibCamera(a.geocalib)
    meta = {"hpe_sha256": sha256(a.hpe.replace(".xml", ".bin")), "geocalib_sha256": sha256(a.geocalib),
            "openvino": __import__("openvino").__version__, "crop_scale_yunet": CROP_SCALE_YUNET,
            "crop_scale_pose": CROP_SCALE_POSE}
    for d in a.dirs:
        rows = measure_dir(d, det, pose, hpe, gc)
        with open(os.path.join(d, "measured2.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        with open(os.path.join(d, "measured2.meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        n = len(rows)
        print(f"{os.path.basename(d)}: {n} renders, openvino {sum(r['ov_pitch'] is not None for r in rows)}, "
              f"yunet {sum(r['crop_src'] == 'yunet' for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
