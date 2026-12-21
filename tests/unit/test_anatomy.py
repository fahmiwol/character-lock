"""Anatomy gate: silhouette width ratios and vertical proportions of a standing full-body figure."""
import numpy as np
import pytest

from character_lock.anatomy import judge, measure

H, W = 1000, 600


def body(shoulder=120, hip=110, waist=80, hip_y=500, knee_y=760, ankle_y=980, top=40):
    """Front silhouette: head, torso trapezoid by rows, two legs; keypoints in the Pose format."""
    m = np.zeros((H, W), bool); cx = W // 2
    m[top:top + 90, cx - 30:cx + 30] = True                       # head
    sh_y = top + 120
    for y in range(sh_y, hip_y + 20):
        t = (y - sh_y) / (hip_y - sh_y)
        half = (shoulder if t < 0.2 else (waist if 0.5 < t < 0.7 else hip if t > 0.9 else (shoulder + hip) / 2)) / 2
        m[y, int(cx - half):int(cx + half)] = True
    m[hip_y:ankle_y, cx - 45:cx - 5] = True; m[hip_y:ankle_y, cx + 5:cx + 45] = True
    kp = {"nose": (cx, top + 50, 1, 0), "l_shoulder": (cx + 50, sh_y, 1, 0), "r_shoulder": (cx - 50, sh_y, 1, 0),
          "l_hip": (cx + 25, hip_y, 1, 0), "r_hip": (cx - 25, hip_y, 1, 0), "l_knee": (cx + 25, knee_y, 1, 0),
          "r_knee": (cx - 25, knee_y, 1, 0), "l_ankle": (cx + 25, ankle_y, 1, 0), "r_ankle": (cx - 25, ankle_y, 1, 0)}
    return m, kp


def test_ratios_follow_the_silhouette():
    m, kp = body(shoulder=120, hip=110)
    r = measure(m, kp)
    hs = 980 - 160
    assert abs(r["D/H"] - 120 / hs) < 0.01
    assert abs(r["D/B"] - 120 / 110) < 0.03
    assert abs(r["W/H"] - 80 / hs) < 0.01


def test_vertical_fractions_from_head_top_to_ankle():
    m, kp = body(hip_y=500, knee_y=760, ankle_y=980, top=40)
    r = measure(m, kp)
    total = 980 - 40
    assert abs(r["hip_frac"] - (500 - 40) / total) < 1e-3
    assert abs(r["knee_frac"] - (760 - 40) / total) < 1e-3
    assert abs(r["thigh_calf"] - (760 - 500) / (980 - 760)) < 1e-3


def test_broader_shoulders_raise_D_over_H():
    a = measure(*body(shoulder=110))["D/H"]; b = measure(*body(shoulder=150))["D/H"]
    assert b > a


BANDS = {"D/H": {"pass": [0.13, 0.16], "edge": 0.01},
         "knee_frac": {"pass": [0.74, 0.78], "edge": 0.01},
         "thigh_calf": {"pass": [0.90, 1.12], "edge": 0.05}}


def test_judge_pass_edge_fail():
    r = {"D/H": 0.145, "knee_frac": 0.76, "thigh_calf": 1.0}
    assert judge(r, BANDS)["verdict"] == "pass"
    r2 = dict(r, **{"knee_frac": 0.785})
    v = judge(r2, BANDS); assert v["verdict"] == "edge" and v["per"]["knee_frac"] == "edge"
    r3 = dict(r, **{"thigh_calf": 1.25})
    assert judge(r3, BANDS)["verdict"] == "fail"


def test_judge_edges_are_inclusive_and_fail_starts_beyond_the_edge():
    assert judge({"D/H": 0.16}, {"D/H": BANDS["D/H"]})["verdict"] == "pass"
    assert judge({"D/H": 0.17}, {"D/H": BANDS["D/H"]})["verdict"] == "edge"
    assert judge({"D/H": 0.1701}, {"D/H": BANDS["D/H"]})["verdict"] == "fail"
    assert judge({"D/H": 0.119}, {"D/H": BANDS["D/H"]})["verdict"] == "fail"


def test_missing_measurement_is_unmeasurable_not_pass():
    assert judge({}, {"D/H": BANDS["D/H"]})["verdict"] == "unmeasurable"
    assert judge({"D/H": None}, {"D/H": BANDS["D/H"]})["verdict"] == "unmeasurable"


def test_merged_arms_make_widths_unmeasurable():
    m, kp = body()
    m[160:700, 100:500] = True                                     # arms glued to the torso: one blob
    r = measure(m, kp)
    assert r["merged_torso"] is True
    assert judge(r, {"D/H": BANDS["D/H"]})["verdict"] == "unmeasurable"


def test_asymmetric_edge():
    b = {"D/H": {"pass": [0.34, 0.362], "edge": [0.01, 0.008]}}
    assert judge({"D/H": 0.331}, b)["verdict"] == "edge"
    assert judge({"D/H": 0.369}, b)["verdict"] == "edge"
    assert judge({"D/H": 0.3705}, b)["verdict"] == "fail"
    assert judge({"D/H": 0.3295}, b)["verdict"] == "fail"


def test_empty_bands_is_unmeasurable_fail_closed():
    assert judge({"D/H": 0.35}, {})["verdict"] == "unmeasurable"
