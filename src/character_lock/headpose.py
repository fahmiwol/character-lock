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
