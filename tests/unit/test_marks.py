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
