"""Local patch: fix one small zone of an approved image without touching the rest.

Flow (generator-agnostic, the pattern known as "inpaint crop and stitch"):
  1. crop()   - box around the zone, padded, snapped to an aspect the generator outputs (1:1, 2:3, 3:2), upscaled
                so the generator draws detail at full resolution. The zone mask is fixed here.
  2. (outside this module) an image editor redraws the crop. Masks given to such editors are only hints: the
     model may repaint the whole crop, so nothing it returns outside the zone is trusted.
  3. stitch() - delta transfer: out = base + alpha * (down(edited) - down(crop)), alpha = feathered zone mask.
                An editor that changes nothing returns the base exactly; resampling loss cancels; pixels where
                alpha == 0 are copied from the base, so they are byte-identical by construction.
                colour_match subtracts the editor's global colour drift, measured on the crop's ring outside the zone.
  4. verify() - proves it: changed pixels outside the zone (must be 0), mean change inside, seam drift.

The base is pinned by sha256 in the spec: stitching onto another image is refused, so a patch cannot land on the
wrong version. Faces stay outside a body zone, so an identity score cannot change.
"""
import hashlib

import numpy as np

ASPECT_TOL = 0.02


def _sha(img):
    h = hashlib.sha256(); h.update(np.ascontiguousarray(img).tobytes()); h.update(str(img.shape).encode())
    return h.hexdigest()


def _resize(img, size):
    import cv2
    w, h = size
    interp = cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_CUBIC
    return cv2.resize(img, (w, h), interpolation=interp)


def alpha_for(mask, feather_px):
    """Feathered zone weight in [0, 1]; exactly 0 farther than feather_px from the zone."""
    import cv2
    m = (mask > 0).astype(np.float32)
    k = 2 * int(feather_px) + 1
    a = cv2.GaussianBlur(m, (k, k), sigmaX=max(1.0, feather_px / 2.5), borderType=cv2.BORDER_CONSTANT)
    a[a < 1e-4] = 0.0
    return np.clip(a, 0.0, 1.0)


def _snap_box(bbox, shape, aspect, pad_px):
    H, W = shape[:2]
    x0, y0, x1, y1 = bbox
    x0 -= pad_px; y0 -= pad_px; x1 += pad_px; y1 += pad_px
    w, h = x1 - x0, y1 - y0; a = aspect[0] / aspect[1]
    if w / h < a:
        w = h * a
    else:
        h = w / a
    if w > W:
        w = W; h = w / a
    if h > H:
        h = H; w = h * a
    w, h = int(round(w)), int(round(h))
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    nx0 = int(round(min(max(cx - w / 2, 0), W - w))); ny0 = int(round(min(max(cy - h / 2, 0), H - h)))
    return [nx0, ny0, nx0 + w, ny0 + h]


def crop(img, mask, aspect=(1, 1), target_long=1024, pad=0.25, feather_px=None, skin_only=False):
    """Returns (crop_image, crop_mask, spec). spec keys starting with '_' are in-memory arrays (not for JSON)."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty zone mask")
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    side = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    feather = int(feather_px if feather_px is not None else max(4, round(0.06 * side)))
    box = _snap_box(bbox, img.shape, aspect, int(round(pad * side)) + feather)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    scale = target_long / max(bw, bh)
    size = (int(round(bw * scale)), int(round(bh * scale)))
    c = _resize(img[y0:y1, x0:x1], size)
    cm = _resize(mask[y0:y1, x0:x1], size)
    alpha, eff = _zone_alpha(img, mask, feather, box, skin_only)
    spec = {"box": box, "aspect": list(aspect), "crop_size": list(size), "scale": round(scale, 6),
            "feather_px": feather, "skin_only": bool(skin_only), "base_shape": list(img.shape),
            "base_sha256": _sha(img), "mask_sha256": _sha(mask), "_alpha": alpha, "_mask": mask, "_effective": eff}
    if skin_only:
        cm = _resize(eff[y0:y1, x0:x1], size)
    return c, cm, spec


def skin_hull(bgr):
    """Skin plus the ink inside it (closing fills tattoo lines); fabric, hair and background stay out."""
    import cv2
    from .marks import skin_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    return cv2.morphologyEx(skin_mask(bgr), cv2.MORPH_CLOSE, k) > 0


def _zone_alpha(img, mask, feather, box, skin_only):
    eff = mask.copy()
    hull = None
    if skin_only:
        hull = skin_hull(img)
        eff = np.where(hull, mask, 0).astype(np.uint8)
    alpha = alpha_for(eff, feather)
    if hull is not None:
        alpha[~hull] = 0.0                                 # never blend into fabric, even inside the feather
    x0, y0, x1, y1 = box
    alpha[:y0, :] = 0; alpha[y1:, :] = 0; alpha[:, :x0] = 0; alpha[:, x1:] = 0
    return alpha, eff


def rebuild_spec(img, mask, public):
    """Re-create the in-memory arrays of a spec saved as JSON (alpha is recomputed, never stored)."""
    if _sha(mask) != public["mask_sha256"]:
        raise ValueError("zone mask differs from the one the crop was made with")
    if _sha(img) != public["base_sha256"]:
        raise ValueError("base image differs from the one the crop was made from (sha256)")
    alpha, eff = _zone_alpha(img, mask, public["feather_px"], public["box"], public.get("skin_only", False))
    return {**public, "_alpha": alpha, "_mask": mask, "_effective": eff}


def _delta(base, edited, spec, colour_match):
    if _sha(base) != spec["base_sha256"]:
        raise ValueError("base image differs from the one the crop was made from (sha256)")
    x0, y0, x1, y1 = spec["box"]; bw, bh = x1 - x0, y1 - y0
    want, got = bw / bh, edited.shape[1] / edited.shape[0]
    if abs(got - want) / want > ASPECT_TOL:
        raise ValueError(f"edited aspect {got:.3f} does not match crop aspect {want:.3f}")
    crop_up = _resize(base[y0:y1, x0:x1], tuple(spec["crop_size"]))
    delta = _resize(edited, (bw, bh)).astype(np.float32) - _resize(crop_up, (bw, bh)).astype(np.float32)
    a = spec["_alpha"][y0:y1, x0:x1]
    if colour_match:
        ring = a == 0
        if ring.sum() > 50:
            delta -= delta[ring].mean(axis=0)
    return (x0, y0, x1, y1), a, delta


def stitch(base, edited, spec, colour_match=True, mode="replace", strength=1.0, heal=False, heal_sigma=0.5):
    """mode 'replace': take the editor's change inside the zone. mode 'add-ink': only darkening is taken (a tattoo
    or mark is added); anything the editor lightened - erased ink, washed-out shading - stays as in the base.
    strength scales the change (1 = as drawn); `ink_match` suggests the value that fades new ink to the old ink level.
    heal=True makes new ink look healed like the ink around it: its darkening is recoloured along the colour of the
    existing ink in the crop ring, then softened with a small blur (heal_sigma, pixels of the base image)."""
    if mode not in ("replace", "add-ink"):
        raise ValueError(f"unknown mode {mode}")
    (x0, y0, x1, y1), a, delta = _delta(base, edited, spec, colour_match)
    delta *= float(strength)
    if heal:
        delta = _heal(base, spec, a, delta, heal_sigma)
    b = base[y0:y1, x0:x1].astype(np.float32)
    region = b + a[..., None] * delta
    if mode == "add-ink":
        darker = (b.sum(axis=2) - region.sum(axis=2)) / 3.0            # positive where the edit darkens
        w = np.clip(darker / 8.0, 0.0, 1.0)[..., None]                 # smooth: full weight from 8 levels darker
        region = b + w * (region - b)
    region = np.clip(np.rint(region), 0, 255).astype(np.uint8)
    if mode == "add-ink":                                              # rounding must not lighten a pixel either
        lighter = region.astype(np.int32).sum(axis=2) > base[y0:y1, x0:x1].astype(np.int32).sum(axis=2)
        region[lighter] = base[y0:y1, x0:x1][lighter]
    out = base.copy()
    out[y0:y1, x0:x1] = np.where((a > 0)[..., None], region, base[y0:y1, x0:x1])
    return out


def _old_ink(base, spec, a, ink_level=15.0):
    """Skin level, existing-ink mask in the crop ring (outside the zone) and the ink's per-channel darkening."""
    x0, y0, x1, y1 = spec["box"]
    box = base[y0:y1, x0:x1].astype(np.float32); L = box.mean(axis=2)
    hull = skin_hull(base)[y0:y1, x0:x1]
    skin_med = float(np.median(L[hull])) if hull.any() else float(np.median(L))
    old = hull & (a == 0) & (L < skin_med - ink_level)
    skin_px = hull & (L >= skin_med - ink_level)
    skin_col = np.median(box[skin_px], axis=0) if skin_px.sum() > 30 else np.median(box.reshape(-1, 3), axis=0)
    drop = None
    if old.sum() > 30:                                   # line ink = darkest 30 % of old ink (washes and shading excluded)
        lines = old & (L <= np.percentile(L[old], 30))
        drop = np.median(skin_col - box[lines], axis=0)
    return skin_med, old, L, drop


def _heal(base, spec, a, delta, sigma):
    import cv2
    _, _, _, drop = _old_ink(base, spec, a)
    dl = np.clip(-delta.mean(axis=2), 0, None)                        # luminance darkening the editor adds
    if drop is not None and drop.mean() > 1:
        w = np.clip(drop, 0, None); w = w / w.mean()                   # old ink colour, mean 1
        dark = (-delta.mean(axis=2)) > 0
        delta = np.where(dark[..., None], -dl[..., None] * w[None, None, :], delta)
    if sigma > 0:
        delta = cv2.GaussianBlur(delta, (0, 0), sigmaX=float(sigma))
    return delta.astype(np.float32)


def ink_match(base, edited, spec, colour_match=True, ink_level=15.0):
    """Suggested strength so the new ink is as dark as the existing ink around the zone (old, faded tattoos).
    old_ink_drop: median darkening of existing ink in the crop ring (outside the zone) vs the median skin;
    new_ink_drop: median darkening the editor adds inside the zone. strength = old / new, clipped to [0.2, 1]."""
    (x0, y0, x1, y1), a, delta = _delta(base, edited, spec, colour_match)
    skin_med, old, L, _ = _old_ink(base, spec, a, ink_level)
    dl = -delta.mean(axis=2)
    new = (a > 0.5) & (dl > ink_level)
    if old.sum() < 30 or new.sum() < 30:
        return {"strength": 1.0, "old_ink_drop": None, "new_ink_drop": None, "note": "not enough ink pixels to match"}
    od = float(np.median(skin_med - L[old])); nd = float(np.median(dl[new]))
    return {"strength": round(float(np.clip(od / nd, 0.2, 1.0)), 3), "old_ink_drop": round(od, 2), "new_ink_drop": round(nd, 2)}


def verify(base, out, spec):
    a = spec["_alpha"]
    diff = np.abs(out.astype(np.int16) - base.astype(np.int16))
    outside = a == 0
    inside = a > 0.5
    ring = (a > 0) & (a < 1)
    return {"outside_changed_px": int((diff.max(axis=2) > 0)[outside].sum()),
            "inside_mean_abs": round(float(diff[inside].mean()) if inside.any() else 0.0, 3),
            "seam_mean_abs": round(float(diff[ring].mean()) if ring.any() else 0.0, 3),
            "zone_px": int(inside.sum())}


def ink(bgr, mask, min_skin=0.10):
    """Ink inside the zone (same measures as the marks gate): dark_ratio, colour_ratio, ink_edges."""
    from character_lock.marks import zone_stats
    return zone_stats(bgr, (mask > 0).astype(np.uint8) * 255, min_skin=min_skin)


def sternum_box(kp, shape, half_width=0.12, top=-0.02, bottom=0.42):
    """Centre-chest zone from pose keypoints (x, y, visibility, z): between the shoulders, from just under the
    shoulder line down the sternum. Fractions are of shoulder span (width) and torso length (height).
    Defaults set on two development images (21 Dec 2026): always inspect guide.png before sending the crop."""
    H, W = shape[:2]
    ms = ((kp["l_shoulder"][0] + kp["r_shoulder"][0]) / 2, (kp["l_shoulder"][1] + kp["r_shoulder"][1]) / 2)
    mh = ((kp["l_hip"][0] + kp["r_hip"][0]) / 2, (kp["l_hip"][1] + kp["r_hip"][1]) / 2)
    span = abs(kp["l_shoulder"][0] - kp["r_shoulder"][0]); torso = float(np.hypot(mh[0] - ms[0], mh[1] - ms[1]))
    x0 = int(round(max(0, ms[0] - half_width * span))); x1 = int(round(min(W, ms[0] + half_width * span)))
    y0 = int(round(max(0, ms[1] + top * torso))); y1 = int(round(min(H, ms[1] + bottom * torso)))
    return x0, y0, x1, y1


def zone_mask(shape, box, form="rect"):
    """rect; 'triangle' pointing down; 'kite' = long diamond pointing down with a pointed top (no flat edge for an
    editor to trace as a straight line)."""
    import cv2
    m = np.zeros(shape[:2], np.uint8); x0, y0, x1, y1 = box
    if form == "kite":
        cx = (x0 + x1) // 2; yw = y0 + int(0.3 * (y1 - y0))
        cv2.fillPoly(m, [np.array([[cx, y0], [x1, yw], [cx, y1], [x0, yw]], np.int32)], 255)
    elif form == "triangle":
        cv2.fillPoly(m, [np.array([[x0, y0], [x1, y0], [(x0 + x1) // 2, y1]], np.int32)], 255)
    else:
        m[y0:y1, x0:x1] = 255
    return m
