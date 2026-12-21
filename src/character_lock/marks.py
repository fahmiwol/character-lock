"""Tattoo/mark gate v0: presence + SIDE per body zone, judged only where skin is visible.

Status: v0, calibrated on 20 images. It does not prove the exact motif (that needs registered decals + local feature matching, planned). It catches the
failures seen in production: tattoos missing on bare skin, the colour sleeve drawn on the wrong arm, ink where the
character has none.

Zones come from pose keypoints (MediaPipe Pose Landmarker; landmark LEFT/RIGHT = the subject's own side).
Per zone: a band along the limb segment -> skin pixels -> arm surface (skin hull, so ink inside it counts) ->
  dark_ratio   = share of surface much darker than the median skin tone (black/grey ink)
  colour_ratio = share of surface with saturated, non-skin hue (green/teal/yellow/blue ink of colour tattoos)
"""
import numpy as np

# MediaPipe pose landmark indices (subject's own left/right)
LM = {"l_hip": 23, "r_hip": 24, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16}
LM_BODY = {**LM, "nose": 0, "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28}   # for reshape.py
ZONES = {"r_upper_arm": ("r_shoulder", "r_elbow"), "l_upper_arm": ("l_shoulder", "l_elbow"),
         "r_forearm": ("r_elbow", "r_wrist"), "l_forearm": ("l_elbow", "l_wrist")}


class Pose:
    def __init__(self, model_path, segmentation=False):
        import mediapipe as mp
        vision = mp.tasks.vision
        opts = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                                            running_mode=vision.RunningMode.IMAGE, num_poses=1,
                                            output_segmentation_masks=segmentation)
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def keypoints(self, bgr):
        import cv2
        import mediapipe as mp
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.pose_landmarks:
            return None
        h, w = bgr.shape[:2]; p = res.pose_landmarks[0]
        return {k: (p[i].x * w, p[i].y * h, p[i].visibility, p[i].z) for k, i in LM.items()}

    def body(self, bgr):
        """Full-body keypoints (LM_BODY) and the person mask (bool HxW); needs segmentation=True. None if no person."""
        import cv2
        import mediapipe as mp
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.pose_landmarks or not res.segmentation_masks:
            return None
        h, w = bgr.shape[:2]; p = res.pose_landmarks[0]
        kp = {k: (p[i].x * w, p[i].y * h, p[i].visibility, p[i].z) for k, i in LM_BODY.items()}
        return kp, res.segmentation_masks[0].numpy_view()[..., 0] > 0.5


def band_mask(shape, a, b, width):
    import cv2
    a = np.array(a[:2], float); b = np.array(b[:2], float); d = b - a
    n = np.array([-d[1], d[0]]); n = n / (np.linalg.norm(n) + 1e-9) * width / 2
    poly = np.array([a + n, b + n, b - n, a - n], np.int32)
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [poly], 255)
    return m


def skin_mask(bgr):
    import cv2
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycc, (40, 135, 85), (255, 180, 135))


def zone_stats(bgr, band, min_skin=0.25):
    """Exposure and ink ratios inside one zone band."""
    import cv2
    area = int((band > 0).sum())
    if area == 0:
        return {"visible": False, "skin": 0.0}
    sk = cv2.bitwise_and(skin_mask(bgr), band)
    skin_share = float((sk > 0).sum()) / area
    if skin_share < min_skin:
        return {"visible": False, "skin": round(skin_share, 3)}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    surface = cv2.bitwise_and(cv2.morphologyEx(sk, cv2.MORPH_CLOSE, k), band)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(float); s = hsv[..., 1].astype(float); hue = hsv[..., 0].astype(float)
    surf = surface > 0
    vmed = float(np.median(v[sk > 0]))
    dark = surf & (v < 0.62 * vmed)
    n = max(1, int(surf.sum()))
    # ink lines: edges strictly inside the skin surface (eroded, so limb outline / sleeve edge do not count),
    # normalised to limb width so image resolution does not change the number
    inner = cv2.erode(surface, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 40, 110) > 0
    ni = max(1, int(inner.sum()))
    # vivid ink measured inside the eroded surface only: clothing at the limb edge (denim, green fabric) is not ink
    colour = inner & (s > 70) & (hue > 25) & (hue < 150)    # yellow..green..teal..blue; skin hue is ~0-20
    return {"visible": True, "skin": round(skin_share, 3), "dark_ratio": round(float(dark.sum()) / n, 4),
            "colour_ratio": round(float(colour.sum()) / ni, 4), "ink_edges": round(float((edges & inner).sum()) / ni, 4)}


def body_turn(kp):
    """Shoulder width / torso length: ~0.8-1.0 facing the camera, ~0.5 three-quarter, <0.3 profile."""
    if len(kp["l_shoulder"]) < 4 or "l_hip" not in kp:
        return None
    sx = abs(kp["l_shoulder"][0] - kp["r_shoulder"][0])
    mid_s = ((kp["l_shoulder"][0] + kp["r_shoulder"][0]) / 2, (kp["l_shoulder"][1] + kp["r_shoulder"][1]) / 2)
    mid_h = ((kp["l_hip"][0] + kp["r_hip"][0]) / 2, (kp["l_hip"][1] + kp["r_hip"][1]) / 2)
    torso = np.hypot(mid_h[0] - mid_s[0], mid_h[1] - mid_s[1])
    return sx / torso if torso > 0 else None


def far_side(kp, zone, max_turn=0.55, margin=0.3):
    """True when the body is turned (shoulder/torso ratio < max_turn) AND this limb is behind the other
    (MediaPipe z: larger = farther). Both are needed: z alone is noisy on frontal shots (measured up to 1.3).
    In such a shot the far arm is hidden by the body, so 'expected mark missing' there is not evidence."""
    turn = body_turn(kp)
    if turn is None or turn >= max_turn:
        return False
    a, b = ZONES[zone]
    other = {"l": "r", "r": "l"}[zone[0]]
    mine = (kp[a][3] + kp[b][3]) / 2; theirs = (kp[other + a[1:]][3] + kp[other + b[1:]][3]) / 2
    return mine - theirs > margin


def measure(bgr, kp, width_frac=0.42):
    out = {}
    for z, (a, b) in ZONES.items():
        if min(kp[a][2], kp[b][2]) < 0.5:
            out[z] = {"visible": False, "skin": None, "note": "keypoint not visible"}
            continue
        length = np.hypot(kp[b][0] - kp[a][0], kp[b][1] - kp[a][1])
        out[z] = zone_stats(bgr, band_mask(bgr.shape, kp[a], kp[b], width_frac * length))
        out[z]["far"] = far_side(kp, z)
    return out


METRIC = {"dark": "dark_ratio", "colour": "colour_ratio", "ink": "ink_edges"}

# Calibrated on the first production vault (20 Dec 2026), eye-labelled: 12 correct images (lock sheets, accepted
# generations, published reel frames) vs 8 wrong ones (vivid roses moved to the other arm x6, no tattoos x2).
#   colour_ratio, any arm zone: correct max 0.001, wrong (vivid/mirrored) >= 0.014 except one at 0.003
#   ink_edges, left forearm:    correct min 0.023, no-tattoo max 0.009
# dark_ratio is NOT used: clean arms scored like tattooed ones (shadows, sleeve edges).
DEFAULT_RULES = {"zones": {"*": {"colour_max": 0.002}, "l_forearm": {"ink_min": 0.018}}}


def judge(stats, rules=DEFAULT_RULES):
    """rules: {"zones": {zone or "*": {"<dark|colour|ink>_<min|max>": x}}}. Only visible zones are judged.
    Returns {"pass", "fails", "judged"}. Zones not visible are not evidence either way."""
    fails, judged = [], []
    for z, st in stats.items():
        if not st.get("visible"):
            continue
        judged.append(z)
        for key, lim in {**rules.get("zones", {}).get("*", {}), **rules.get("zones", {}).get(z, {})}.items():
            name, bound = key.rsplit("_", 1)
            val = st[METRIC[name]]
            if bound == "min" and st.get("far"):
                continue                       # far-side limb: absence is not evidence
            if bound == "min" and val < lim:
                fails.append(f"{z}: {name} {val} < {lim} (expected mark missing)")
            if bound == "max" and val > lim:
                fails.append(f"{z}: {name} {val} > {lim} (unexpected mark)")
    return {"pass": not fails, "fails": fails, "judged": judged}
