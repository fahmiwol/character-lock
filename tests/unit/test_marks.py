import numpy as np
from character_lock.marks import band_mask, judge, zone_stats

SKIN = (150, 175, 225)   # BGR light skin, inside the YCrCb skin range


def arm(ink=None):
    img = np.zeros((200, 200, 3), np.uint8); img[:] = SKIN
    if ink == "lines":
        for y in range(40, 160, 12):
            img[y:y + 2, 60:140] = (60, 60, 70)                 # thin grey ink strokes
    if ink == "vivid":
        for y in range(50, 150, 25):
            img[y:y + 12, 80:120] = (60, 170, 40)               # small saturated green ink leaves inside skin
    return img


def stats(img):
    return zone_stats(img, band_mask(img.shape, (100, 10), (100, 190), 120))


def test_clean_skin_has_no_ink():
    s = stats(arm())
    assert s["visible"] and s["ink_edges"] < 0.005 and s["colour_ratio"] == 0


def test_line_tattoo_raises_ink_edges_not_colour():
    s = stats(arm("lines"))
    assert s["ink_edges"] > 0.05 and s["colour_ratio"] == 0


def test_vivid_ink_detected():
    assert stats(arm("vivid"))["colour_ratio"] > 0.01


def test_covered_zone_is_not_judged():
    img = np.zeros((200, 200, 3), np.uint8); img[:] = (40, 40, 40)   # dark sleeve
    s = {"l_forearm": stats(img)}
    assert s["l_forearm"]["visible"] is False
    assert judge(s)["pass"] is True and judge(s)["judged"] == []


def test_default_rules():
    assert judge({"l_forearm": stats(arm())})["pass"] is False            # marks missing
    assert judge({"l_forearm": stats(arm("lines"))})["pass"] is True
    assert judge({"r_upper_arm": stats(arm("vivid"))})["pass"] is False   # fresh vivid ink anywhere


def test_limb_outline_is_not_ink():
    img = np.zeros((200, 200, 3), np.uint8); img[:] = (90, 120, 60)   # background
    img[:, 70:130] = SKIN                                              # clean arm, narrower than the band
    s = zone_stats(img, band_mask(img.shape, (100, 10), (100, 190), 120))
    assert s["visible"] and s["ink_edges"] < 0.005


def test_far_side_limb_skips_presence_rule_but_not_vivid_rule():
    from character_lock.marks import far_side
    def pose(shoulder_dx):
        return {"l_shoulder": (100 + shoulder_dx, 100, 1, 0.4), "l_elbow": (0, 0, 1, 0.4), "l_wrist": (0, 0, 1, 0.4),
                "r_shoulder": (100, 100, 1, 0.0), "r_elbow": (0, 0, 1, 0.0), "r_wrist": (0, 0, 1, 0.0),
                "l_hip": (100 + shoulder_dx, 300, 1, 0.4), "r_hip": (100, 300, 1, 0.0)}
    assert far_side(pose(20), "l_forearm") is True and far_side(pose(20), "r_forearm") is False   # profile
    assert far_side(pose(180), "l_forearm") is False                                               # frontal: z ignored
    clean = {**stats(arm()), "far": True}
    assert judge({"l_forearm": clean})["pass"] is True
    vivid = {**stats(arm("vivid")), "far": True}
    assert judge({"l_forearm": vivid})["pass"] is False
