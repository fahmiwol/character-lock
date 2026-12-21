"""3D head pose in degrees (MediaPipe Face Landmarker transformation matrix).

Why not the 5 YuNet points: their ratios barely move when the face is seen from above or below (vertical
foreshortening scales nose and mouth distances alike). Measured on the first vault: a clear from-below shot read
as level. The 3D pose does separate it.

Gotchas measured on the first vault:
- the model reports frontal faces at about +20..+24 deg pitch: always use pitch RELATIVE to the median of the
  character's own frontal T0 references (`baseline`), never the raw number;
- pose is the head relative to the CAMERA. A camera above the subject while she looks up into the lens is a
  frontal face (it adds nothing to the "from above" cell). For a real from-above reference she must look ahead,
  past the camera.
"""
import numpy as np


def angles_from_matrix(m):
    """4x4 (or 3x3) facial transformation matrix -> (pitch, yaw, roll) in degrees."""
    R = np.asarray(m, float)[:3, :3]
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(pitch), float(yaw), float(roll)


# Calibrated 2026-12-21 on AFLW2000-3D (n=1012 near-frontal, split half/half): the estimator reads
# camera-above tilt at slope ~0.79 (camera-below ~1.06), so a true 15 deg from above reads about +11.5.
# Held-out half: true-above caught 84% (vs 60% at +15), false-above 9% (vs 3%). Per-image error is about
# +-5 deg in true angle, so readings near the band still need a human look. Reproduce with
# scripts/calibrate_pitch.py.
UP_BAND_CALIBRATED = 11.5


def pitch_cell(pitch, baseline, band=15.0, band_up=None):
    """Relative pitch: camera above the face -> positive -> 'atas'; camera below -> 'bawah'.

    `band_up` sets the upper threshold separately (use UP_BAND_CALIBRATED); default keeps the old symmetric rule.
    """
    rel = pitch - baseline
    up = band if band_up is None else band_up
    return "atas" if rel > up else "bawah" if rel < -band else "datar"


class HeadPose:
    def __init__(self, model_path):
        import mediapipe as mp
        v = mp.tasks.vision
        self.lm = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            output_facial_transformation_matrixes=True, num_faces=4))

    def poses(self, bgr):
        import cv2
        import mediapipe as mp
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        r = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [angles_from_matrix(m) for m in (r.facial_transformation_matrixes or [])]


# --- YuNet crop reader ("MPC") ---------------------------------------------------------------------------------
# Measured on CC0 proxies (rounds kal4-kal6, 2026-12-21): above ~30 deg camera elevation the landmarker's own face
# detector misses long-haired faces (1/14 at 35-45 deg) while YuNet still finds them (14/14). Feeding the landmarker
# a fixed square crop around the YuNet box restores the reading (20/20 on unseen variants, frozen line sd 1.46 deg).
# The crop hides where the face sits in the frame, so the reading follows the eye->camera RAY, not the lens axis.
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
CROP_SCALE = 1.6  # square side / longer side of the YuNet box (proxy tune set: 1.6 sd 1.42, 2.2 sd 1.65)
CROP_PX = 512
YUNET_SCORE = 0.6


def crop_face_yunet(bgr, det, scale=CROP_SCALE, size=CROP_PX):
    """Fixed-rule square crop around the highest-scoring YuNet face, edge-replicated where it leaves the image.
    Returns (crop, box) or (None, None)."""
    import cv2
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    if faces is None or not len(faces):
        return None, None
    f = max(faces, key=lambda q: q[14])
    x, y, bw, bh = (float(v) for v in f[:4])
    side = scale * max(bw, bh)
    pad = int(side) + 1
    big = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(x + bw / 2 - side / 2)) + pad, int(round(y + bh / 2 - side / 2)) + pad
    s = int(round(side))
    box = {"score": round(float(f[14]), 4), "side_px": round(side, 1), "cx": round(x + bw / 2, 1), "cy": round(y + bh / 2, 1)}
    return cv2.resize(big[y0:y0 + s, x0:x0 + s], (size, size)), box


class CropHeadPose:
    """Face Landmarker on a YuNet crop. `poses(bgr)` returns [] or one (pitch, yaw, roll)."""

    def __init__(self, landmarker_path, yunet_path, score=YUNET_SCORE):
        import cv2
        self.hp = HeadPose(landmarker_path)
        self.det = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), score, 0.3, 5000)

    def poses(self, bgr):
        crop, _ = crop_face_yunet(bgr, self.det)
        return self.hp.poses(crop)[:1] if crop is not None else []


def hybrid_pitch(bgr, full, crop):
    """Gate reading for the angle cell: full-image landmarker when it finds exactly one face (the calibrated rule),
    else the YuNet-crop reader. Returns (pitch, source) with source in {"full", "mpc", None}. Each source has its
    own baseline and band (do not mix a full-image baseline with a crop reading)."""
    p = full.poses(bgr)
    if len(p) == 1:
        return p[0][0], "full"
    c = crop.poses(bgr) if crop is not None else []
    return (c[0][0], "mpc") if c else (None, None)


# Calibrated 2026-12-21 (round kal7) on AFLW2000-3D real photos, split A (tune, n=509) / B (held out, n=510):
# the crop reader reads camera-above at slope 0.744 (proxy: 0.740); a true 15 deg reads +11.4 relative.
# Held-out B: caught 84.6 % (full image 86.5 %), false-above 0.5 % (0.5 %), residual sd 4.76 deg (4.73).
# Hybrid (full first, crop only when the full image yields no single face) equals the full reader on B and adds
# the faces the full image misses (proxy: long hair at 35-45 deg 20/20 vs 1/14). Reproduce:
# scripts/calibrate_aflw_hybrid.py. Use only through a dated amendment the owner accepted (default reader: full).
UP_BAND_MPC = 11.4
EDGE_DEG = 3.0  # readings within this of the upper band are "tepi" (per-image error is about +-5 deg true)


def pose_cell(pitch, source, baselines, bands, band_down=15.0, edge=EDGE_DEG):
    """Cell for one reading from `hybrid_pitch`: relative to the SAME source's frontal baseline, with that source's
    upper band. Returns (rel, cell, edge_flag); (None, None, None) when nothing was read."""
    if pitch is None or source not in baselines or baselines[source] is None:
        return None, None, None
    rel = pitch - baselines[source]
    cell = pitch_cell(pitch, baselines[source], band=band_down, band_up=bands[source])
    return rel, cell, abs(rel - bands[source]) < edge
