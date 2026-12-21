"""Body reshape: slim limbs and hips with a smooth, monotone horizontal remap.

Why a remap and not a generator: the pixels that are moved are the original pixels (tattoos are compressed, never
redrawn), rows above the shoulders are never touched, and the map is checked to be monotone (no fold, no tear).
Limits: a remap can only move what is there. It cannot open a gap between touching thighs; use a strong editor on
a `body_zone` and stitch it back with `patch.stitch` for that (see docs/02-arsitektur/WORKFLOW-TAMBAL-LOKAL.md).

Keypoints use the `marks.Pose` format: name -> (x, y, visibility, z), names l_/r_ shoulder, elbow, wrist, hip,
knee, ankle, plus nose. `mask` is the person mask (bool HxW).
"""
import numpy as np

K_MIN, K_MAX = 0.7, 1.0          # strongest slimming allowed: 30 % of a limb's outer half-width


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _check(name, k):
    if not (K_MIN <= float(k) <= K_MAX):
        raise ValueError(f"{name}={k} outside [{K_MIN}, {K_MAX}]")


def _xy(kp, name):
    return np.array(kp[name][:2], dtype=np.float32)


def _outer_edge(mask, axis, y0, y1, out_dir):
    """Per row, how far the person mask reaches outward from the limb axis."""
    h, w = mask.shape
    edge = np.zeros(h, np.float32)
    for y in range(int(max(0, np.ceil(y0))), int(min(h, y1))):
        x = int(round(axis[y])); d = 0
        while 0 <= x + out_dir * (d + 1) < w and mask[y, x + out_dir * (d + 1)]:
            d += 1
        edge[y] = d
    k = 9                                              # vertical smoothing of the edge profile
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= ker.sum()
    return np.convolve(edge, ker, mode="same").astype(np.float32)


def _limb(src_x, xs, mask, pts, out_dir, k_up, low):
    """Narrow one limb (3 points: root, joint, end) from its OUTER side; the side touching the body stays."""
    h = mask.shape[0]
    yy = np.arange(h, dtype=np.float32)
    order = np.argsort(pts[:, 1])
    py, px = pts[order, 1], pts[order, 0]
    y0, y1 = float(py[0]), float(py[-1])
    if y1 - y0 < 10:
        return
    axis = np.interp(yy, py, px)
    edge = _outer_edge(mask, axis, y0, y1, out_dir)
    k = np.where(yy < pts[1, 1], k_up, 1.0 - (1.0 - k_up) * low).astype(np.float32)
    wy = _smooth((yy - y0) / (0.12 * (y1 - y0))) * _smooth((y1 - yy) / (0.15 * (y1 - y0)))
    u = out_dir * (xs - axis[:, None])                 # output distance, outward positive
    e = edge[:, None]; kk = k[:, None]
    inner = e * kk
    band = np.maximum(e * 0.6, 12.0)
    g = np.where(u <= inner, u / kk, u + (e - inner) * (1.0 - _smooth((u - inner) / band)))
    g = np.where(u > 0, g, u)                          # inner side untouched
    blend = wy[:, None] * (e > 3)
    src_x += (blend * out_dir * (g - u)).astype(np.float32)


def slim_map(shape, kp, mask, k_arm=0.86, k_hip=0.93, k_leg=1.0, k_shoulder=1.0):
    """Source-x map (float32 HxW) for cv2.remap. k = remaining fraction of the outer half-width (1 = unchanged)."""
    for n, v in (("k_arm", k_arm), ("k_hip", k_hip), ("k_leg", k_leg), ("k_shoulder", k_shoulder)):
        _check(n, v)
    h, w = shape[:2]
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    src_x = xs.copy()
    cx = float((_xy(kp, "l_shoulder")[0] + _xy(kp, "r_shoulder")[0] + _xy(kp, "l_hip")[0] + _xy(kp, "r_hip")[0]) / 4)
    limbs = []
    if k_arm < 1.0:
        limbs += [("r_shoulder", "r_elbow", "r_wrist", k_arm, 0.6), ("l_shoulder", "l_elbow", "l_wrist", k_arm, 0.6)]
    if k_leg < 1.0:
        limbs += [("r_hip", "r_knee", "r_ankle", k_leg, 0.75), ("l_hip", "l_knee", "l_ankle", k_leg, 0.75)]
    for a, b, c, k_up, low in limbs:
        pts = np.array([_xy(kp, a), _xy(kp, b), _xy(kp, c)])
        out_dir = 1 if pts[:, 0].mean() > cx else -1
        _limb(src_x, xs, mask, pts, out_dir, k_up, low)
    sh_y = float((_xy(kp, "l_shoulder")[1] + _xy(kp, "r_shoulder")[1]) / 2)
    hip_y = float((_xy(kp, "l_hip")[1] + _xy(kp, "r_hip")[1]) / 2)
    if k_hip < 1.0:
        kn_y = float((_xy(kp, "l_knee")[1] + _xy(kp, "r_knee")[1]) / 2)
        top, mid, bot = sh_y + 0.55 * (hip_y - sh_y), hip_y, hip_y + 0.45 * (kn_y - hip_y)
        yy = np.arange(h, dtype=np.float32)
        wy = np.where(yy < mid, _smooth((yy - top) / (mid - top)), _smooth((bot - yy) / (bot - mid)))
        half = abs(float(_xy(kp, "l_hip")[0] - _xy(kp, "r_hip")[0])) * 1.9
        d = xs - cx
        fall = 1.0 - _smooth((np.abs(d) - half) / (0.5 * half))
        kx = 1.0 + (1.0 / k_hip - 1.0) * fall * wy[:, None]
        src_x += ((d * kx - d) * (np.abs(d) < 1.5 * half)).astype(np.float32)
    nose_y = float(_xy(kp, "nose")[1]) if "nose" in kp else sh_y - 0.4 * (hip_y - sh_y)
    face_rows = int(max(0, nose_y + 0.55 * (sh_y - nose_y)))   # head and upper neck: never touched
    if k_shoulder < 1.0:
        # narrow the shoulder line toward the centre: full strength from the shoulders to the armpits,
        # fading out above (neck) and below (mid torso); far from the body it is the identity
        yy = np.arange(h, dtype=np.float32)
        a0, a1, b0, b1 = face_rows, sh_y, sh_y + 0.2 * (hip_y - sh_y), sh_y + 0.45 * (hip_y - sh_y)
        wy = _smooth((yy - a0) / max(1.0, a1 - a0)) * (1.0 - _smooth((yy - b0) / max(1.0, b1 - b0)))
        half = abs(float(_xy(kp, "l_shoulder")[0] - _xy(kp, "r_shoulder")[0])) * 0.8
        d = xs - cx
        fall = 1.0 - _smooth((np.abs(d) - half) / (0.5 * half))
        kx = 1.0 + (1.0 / k_shoulder - 1.0) * fall * wy[:, None]
        src_x += ((d * kx - d) * (np.abs(d) < 1.5 * half)).astype(np.float32)
    src_x[:face_rows] = xs[:face_rows]
    return src_x.astype(np.float32), {"face_rows": face_rows, "centre_x": round(cx, 1)}


def is_monotone(src_x):
    """True when every row samples strictly left-to-right (no fold, no duplicated or reversed pixels)."""
    return bool((np.diff(src_x, axis=1) > 0).all())


def apply_map(img, src_x):
    """Remap; pixels whose source is their own position are copied byte-for-byte."""
    import cv2
    h, w = img.shape[:2]
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    out = cv2.remap(img, src_x.astype(np.float32), ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    still = np.abs(src_x - np.arange(w, dtype=np.float32)[None, :]) <= 1e-3
    out[still] = img[still]
    return out


def body_zone(shape, kp, mask, top=0.38, bottom=0.45, arm_band=0.035, margin=0.11):
    """Waist-to-calf zone (uint8 0/255) for a generative body edit, arms removed so their tattoos stay original.

    top: start as a fraction shoulder->hip (0.38 keeps the chest outside); bottom: knee->ankle fraction.
    arm_band: width of the excluded band around each arm, as a fraction of the image width.
    """
    import cv2
    h, w = shape[:2]
    sh = (_xy(kp, "l_shoulder") + _xy(kp, "r_shoulder")) / 2
    hip = (_xy(kp, "l_hip") + _xy(kp, "r_hip")) / 2
    kn = (_xy(kp, "l_knee") + _xy(kp, "r_knee")) / 2
    an = (_xy(kp, "l_ankle") + _xy(kp, "r_ankle")) / 2
    y0 = int(sh[1] + top * (hip[1] - sh[1])); y1 = int(kn[1] + bottom * (an[1] - kn[1]))
    xs = [_xy(kp, n)[0] for n in ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle")]
    half = (max(xs) - min(xs)) / 2 + margin * w
    z = np.zeros((h, w), np.uint8)
    z[max(0, y0):min(h, y1), int(max(0, hip[0] - half)):int(min(w, hip[0] + half))] = 255
    arms = np.zeros((h, w), np.uint8)
    for a, b, c in (("r_shoulder", "r_elbow", "r_wrist"), ("l_shoulder", "l_elbow", "l_wrist")):
        for p, q in ((_xy(kp, a), _xy(kp, b)), (_xy(kp, b), _xy(kp, c))):
            cv2.line(arms, tuple(int(v) for v in p), tuple(int(v) for v in q), 255, max(1, int(arm_band * w)))
    arms = cv2.dilate(arms & (mask.astype(np.uint8) * 255), np.ones((5, 5), np.uint8))
    z[arms > 0] = 0
    return z
