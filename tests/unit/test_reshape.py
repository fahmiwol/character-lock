"""Body reshape (slimming) by a monotone horizontal remap: face rows untouched, limbs narrower from the outside."""
import numpy as np
import pytest

from character_lock.reshape import apply_map, body_zone, is_monotone, slim_map

H, W = 900, 600
BG = (190, 190, 190)


def figure():
    """Synthetic front-facing figure: head, torso, arms hanging apart from the torso, legs; kp in the Pose format."""
    img = np.zeros((H, W, 3), np.uint8); img[:] = BG
    mask = np.zeros((H, W), bool)

    def box(x0, y0, x1, y1, col):
        img[y0:y1, x0:x1] = col; mask[y0:y1, x0:x1] = True

    box(270, 40, 330, 120, (120, 150, 200))      # head (face rows)
    box(230, 140, 370, 420, (30, 30, 30))        # torso
    box(170, 140, 210, 300, (110, 140, 190))     # right arm upper (image left)
    box(172, 300, 206, 430, (110, 140, 190))     # right forearm
    box(390, 140, 430, 300, (110, 140, 190))     # left arm upper
    box(394, 300, 428, 430, (110, 140, 190))     # left forearm
    box(240, 420, 296, 840, (115, 145, 195))     # right leg
    box(304, 420, 360, 840, (115, 145, 195))     # left leg
    for y in range(150, 290, 12):                # "tattoo" stripes on the right upper arm
        img[y:y + 3, 176:204] = (20, 60, 20)
    kp = {"nose": (300, 90, 1, 0), "r_shoulder": (200, 150, 1, 0), "l_shoulder": (400, 150, 1, 0),
          "r_elbow": (190, 300, 1, 0), "l_elbow": (410, 300, 1, 0), "r_wrist": (189, 425, 1, 0), "l_wrist": (411, 425, 1, 0),
          "r_hip": (268, 430, 1, 0), "l_hip": (332, 430, 1, 0), "r_knee": (268, 620, 1, 0), "l_knee": (332, 620, 1, 0),
          "r_ankle": (268, 830, 1, 0), "l_ankle": (332, 830, 1, 0)}
    return img, mask, kp


def run_width(m, y, x):
    row = m[y]
    if not row[x]:
        return 0
    a = b = x
    while a > 0 and row[a - 1]: a -= 1
    while b < len(row) - 1 and row[b + 1]: b += 1
    return b - a + 1


def skin_like(img):
    return np.abs(img.astype(int) - np.array(BG)).sum(axis=2) > 30


def test_identity_when_nothing_is_slimmed():
    img, mask, kp = figure()
    src_x, info = slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=1.0)
    out = apply_map(img, src_x)
    assert np.array_equal(out, img)


def test_map_is_monotone_for_the_supported_range():
    img, mask, kp = figure()
    for k in (0.8, 0.9):                                          # stacked arm+hip+leg at these strengths
        src_x, _ = slim_map(img.shape, kp, mask, k_arm=k, k_hip=k, k_leg=k)
        assert is_monotone(src_x)


def test_face_rows_are_byte_identical():
    img, mask, kp = figure()
    src_x, info = slim_map(img.shape, kp, mask, k_arm=0.8, k_hip=0.88, k_leg=0.85)
    out = apply_map(img, src_x)
    assert np.array_equal(out[:135], img[:135])                    # everything above the shoulders
    assert info["face_rows"] == 135 or info["face_rows"] <= 140


def test_upper_arm_gets_narrower_by_about_k():
    img, mask, kp = figure()
    src_x, _ = slim_map(img.shape, kp, mask, k_arm=0.8, k_hip=1.0)
    out = skin_like(apply_map(img, src_x))
    before, after = run_width(mask, 220, 190), run_width(out, 220, 190)
    assert before == 40
    assert 0.7 * before <= after <= 0.92 * before                   # outer half narrowed (inner side kept)


def test_arm_tattoo_is_compressed_not_erased():
    img, mask, kp = figure()
    src_x, _ = slim_map(img.shape, kp, mask, k_arm=0.8, k_hip=1.0)
    out = apply_map(img, src_x)
    dark = (out[150:290, 160:215].sum(axis=2) < 150).sum()
    assert dark > 0.6 * (img[150:290, 160:215].sum(axis=2) < 150).sum()


def test_hips_get_narrower():
    img, mask, kp = figure()
    src_x, _ = slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=0.85)
    out = skin_like(apply_map(img, src_x))
    span = lambda m: np.ptp(np.where(m[470])[0])                    # outer edge to outer edge of both legs
    assert span(out) < 0.95 * span(skin_like(img))


def test_legs_narrow_only_when_asked():
    img, mask, kp = figure()
    a, _ = slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=1.0, k_leg=1.0)
    b, _ = slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=1.0, k_leg=0.8)
    xs = np.arange(W, dtype=np.float32)[None, :]
    assert np.abs(a[650] - xs).max() < 1e-3
    assert run_width(skin_like(apply_map(img, b)), 650, 250) < 56


@pytest.mark.parametrize("bad", [0.5, 1.2, 0.0])
def test_refuses_out_of_range_strength(bad):
    img, mask, kp = figure()
    with pytest.raises(ValueError):
        slim_map(img.shape, kp, mask, k_arm=bad, k_hip=1.0)


def test_is_monotone_detects_a_fold():
    xs = np.tile(np.arange(10, dtype=np.float32), (3, 1))
    assert is_monotone(xs)
    xs[1, 5] = 3.0
    assert not is_monotone(xs)


def test_body_zone_starts_below_chest_and_excludes_arms():
    img, mask, kp = figure()
    z = body_zone(img.shape, kp, mask, top=0.38, arm_band=0.035)
    rows = np.where(z.any(axis=1))[0]
    sh_y, hip_y = 150, 430
    assert abs(rows.min() - int(sh_y + 0.38 * (hip_y - sh_y))) <= 1   # chest (and its tattoo) stays outside
    assert rows.max() > 620                                           # reaches below the knees
    wide = body_zone(img.shape, kp, mask, top=0.38, arm_band=0.035, margin=0.2)   # zone box covers the arms
    assert not wide[380, 189] and not wide[380, 411]                  # forearms excluded
    assert wide[380, 300]
    assert z[600, 268]                                                # leg included


def test_is_monotone_rejects_a_plateau():
    xs = np.tile(np.arange(10, dtype=np.float32), (2, 1)); xs[0, 4] = xs[0, 3]
    assert not is_monotone(xs)


def test_shoulders_get_narrower_and_head_stays():
    img, mask, kp = figure()
    src_x, info = slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=1.0, k_shoulder=0.85)
    assert is_monotone(src_x)
    out = apply_map(img, src_x)
    assert np.array_equal(out[:info["face_rows"]], img[:info["face_rows"]])
    span = lambda m, y: np.ptp(np.where(m[y])[0])
    assert span(skin_like(out), 200) < 0.93 * span(skin_like(img), 200)     # arm-to-arm span at the shoulders
    assert span(skin_like(out), 700) == span(skin_like(img), 700)           # legs untouched


def test_shoulder_strength_is_range_checked():
    img, mask, kp = figure()
    with pytest.raises(ValueError):
        slim_map(img.shape, kp, mask, k_arm=1.0, k_hip=1.0, k_shoulder=0.6)


def test_head_rows_protected_even_when_a_limb_reaches_them():
    """A raised arm puts the limb map into the face rows; the head-row reset must still keep them byte-identical."""
    img, mask, kp = figure()
    kp = dict(kp); kp["r_elbow"] = (190, 120, 1, 0); kp["r_wrist"] = (190, 60, 1, 0)
    m2 = mask.copy(); m2[50:300, 172:208] = True; img2 = img.copy(); img2[50:300, 172:208] = (110, 140, 190)
    src_x, info = slim_map(img2.shape, kp, m2, k_arm=0.75, k_hip=1.0)
    xs = np.arange(img2.shape[1], dtype=np.float32)[None, :]
    assert np.abs(src_x[60:info["face_rows"]] - xs).max() == 0
    assert np.abs(src_x[info["face_rows"]:250] - xs).max() > 1          # the arm below the line is still slimmed
    out = apply_map(img2, src_x)
    assert np.array_equal(out[:info["face_rows"]], img2[:info["face_rows"]])


def test_face_row_line_sits_at_least_half_way_from_nose_to_shoulders():
    img, mask, kp = figure()
    _, info = slim_map(img.shape, kp, mask, k_arm=0.9, k_hip=1.0)
    nose_y, sh_y = 90, 150
    assert nose_y + 0.5 * (sh_y - nose_y) <= info["face_rows"] < sh_y
