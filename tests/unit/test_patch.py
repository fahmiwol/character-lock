"""Local patch (crop -> external edit -> stitch back): pixels outside the edit zone must stay byte-identical."""
import json

import numpy as np
import pytest

from character_lock.patch import crop, ink, rebuild_spec, stitch, sternum_box, verify

SKIN = (150, 175, 225)


def base_image(h=600, w=400):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)        # textured, so any leak is visible
    img[200:420, 120:280] = SKIN                                  # a skin patch where the edit happens
    return img


def box_mask(shape, x0, y0, x1, y1):
    m = np.zeros(shape[:2], np.uint8); m[y0:y1, x0:x1] = 255
    return m


def test_identity_edit_returns_the_base_exactly():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    out = stitch(img, c, spec)
    assert np.array_equal(out, img)


def test_pixels_outside_the_zone_never_change():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    edited = np.full_like(c, 20)                                   # generator repainted the whole crop
    alpha = np.asarray(spec["_alpha"])
    for cm_on in (False, True):
        out = stitch(img, edited, spec, colour_match=cm_on)
        rep = verify(img, out, spec)
        assert rep["outside_changed_px"] == 0
        assert np.array_equal(out[alpha == 0], img[alpha == 0])
    assert verify(img, stitch(img, edited, spec, colour_match=False), spec)["inside_mean_abs"] > 50


def test_stitch_refuses_a_different_base():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    other = img.copy(); other[0, 0] ^= 1
    with pytest.raises(ValueError, match="base"):
        stitch(other, c, spec)


def test_stitch_refuses_wrong_aspect_from_the_generator():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    wrong = np.zeros((768, 512, 3), np.uint8)                       # 2:3 back for a 1:1 crop
    with pytest.raises(ValueError, match="aspect"):
        stitch(img, wrong, spec)


def test_crop_box_has_the_requested_aspect_and_stays_inside_the_image():
    img = base_image(); m = box_mask(img.shape, 0, 0, 60, 90)       # zone touching the corner
    c, cm, spec = crop(img, m, aspect=(2, 3), target_long=768)
    x0, y0, x1, y1 = spec["box"]
    assert 0 <= x0 < x1 <= img.shape[1] and 0 <= y0 < y1 <= img.shape[0]
    assert abs((x1 - x0) / (y1 - y0) - 2 / 3) < 0.02
    assert max(c.shape[:2]) == 768 and cm.shape[:2] == c.shape[:2]


def test_colour_match_removes_a_global_shift_from_the_generator():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    shifted = np.clip(c.astype(int) + 40, 0, 255).astype(np.uint8)
    raw = verify(img, stitch(img, shifted, spec, colour_match=False), spec)
    fixed = verify(img, stitch(img, shifted, spec, colour_match=True), spec)
    assert fixed["seam_mean_abs"] < raw["seam_mean_abs"] / 3


def test_spec_is_json_serialisable_without_private_arrays():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    _, _, spec = crop(img, m, aspect=(1, 1), target_long=512)
    public = {k: v for k, v in spec.items() if not k.startswith("_")}
    json.dumps(public)
    assert len(public["base_sha256"]) == 64 and public["feather_px"] > 0


def test_ink_lines_measured_inside_the_zone():
    img = np.zeros((300, 300, 3), np.uint8); img[:] = SKIN
    m = box_mask(img.shape, 80, 60, 220, 260)
    plain = ink(img, m)
    for y in range(80, 240, 14):
        img[y:y + 2, 100:200] = (70, 70, 80)
    lined = ink(img, m)
    assert lined["ink_edges"] > plain["ink_edges"] + 0.03


def test_sternum_box_sits_between_the_shoulders_below_the_collarbone():
    kp = {"l_shoulder": (300, 200, 0.99, 0), "r_shoulder": (100, 200, 0.99, 0),
          "l_hip": (280, 500, 0.99, 0), "r_hip": (120, 500, 0.99, 0)}
    x0, y0, x1, y1 = sternum_box(kp, (800, 400, 3))
    assert 150 < x0 < 200 < x1 < 250          # centred on the mid-shoulder line, narrower than the shoulders
    assert 185 <= y0 < 260 and 300 < y1 < 360  # from about the shoulder line down the sternum


def test_verify_catches_a_planted_leak_outside_the_zone():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512)
    out = stitch(img, c, spec)
    out[5, 5] ^= 7; out[590, 390, 1] ^= 1                          # two pixels far from the zone
    assert verify(img, out, spec)["outside_changed_px"] == 2


def test_skin_only_never_touches_fabric_inside_the_zone():
    img = base_image(); img[330:420, 120:280] = (20, 20, 20)       # black fabric over the lower part of the zone
    m = box_mask(img.shape, 150, 240, 250, 400)
    c, cm, spec = crop(img, m, aspect=(1, 1), target_long=512, skin_only=True)
    out = stitch(img, np.full_like(c, 200), spec, colour_match=False)
    assert np.array_equal(out[330:420, 120:280], img[330:420, 120:280])   # fabric byte-identical
    assert verify(img, out, spec)["inside_mean_abs"] > 10                # skin part did change
    assert verify(img, out, spec)["outside_changed_px"] == 0
    spec2 = rebuild_spec(img, spec["_mask"], {k: v for k, v in spec.items() if not k.startswith("_")})
    assert np.array_equal(spec2["_alpha"], spec["_alpha"])              # recomputed identically from the pinned base


def test_rebuild_refuses_another_base():
    img = base_image(); m = box_mask(img.shape, 150, 240, 250, 380)
    _, _, spec = crop(img, m, aspect=(1, 1), target_long=512, skin_only=True)
    other = img.copy(); other[10, 10] ^= 3
    with pytest.raises(ValueError, match="base"):
        rebuild_spec(other, m, {k: v for k, v in spec.items() if not k.startswith("_")})
