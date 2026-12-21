"""CLI reshape-slim / body-zone with an injected pose (no model file needed)."""
import json
import cv2
import numpy as np
import pytest

import character_lock.marks as M
from character_lock.cli import main
from test_reshape import figure


@pytest.fixture
def fake_pose(monkeypatch):
    img, mask, kp = figure()

    class FakePose:
        def __init__(self, *a, **k): pass
        def body(self, bgr): return kp, mask
    monkeypatch.setattr(M, "Pose", FakePose)
    return img


def test_slim_writes_output_and_report(tmp_path, fake_pose, capsys):
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose); out = tmp_path / "out.png"
    assert main(["reshape-slim", "--image", str(src), "--out", str(out), "--arm", "0.8", "--hip", "0.9"]) == 0
    rep = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rep["monotone"] and rep["head_rows_changed_px"] == 0 and rep["changed_px"] > 0
    assert json.load(open(str(out) + ".reshape.json"))["k_arm"] == 0.8
    assert np.array_equal(cv2.imread(str(out))[:rep["face_rows"]], fake_pose[:rep["face_rows"]])


def test_slim_refuses_a_folding_map(tmp_path, fake_pose, monkeypatch):
    import character_lock.reshape as R
    monkeypatch.setattr(R, "is_monotone", lambda s: False)
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose); out = tmp_path / "out.png"
    assert main(["reshape-slim", "--image", str(src), "--out", str(out)]) == 1
    assert not out.exists()


def test_slim_refuses_a_change_in_the_head_rows(tmp_path, fake_pose, monkeypatch):
    import character_lock.reshape as R
    real = R.apply_map
    def leaky(img, src_x):
        o = real(img, src_x); o[5, 5] ^= 7; return o
    monkeypatch.setattr(R, "apply_map", leaky)
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose); out = tmp_path / "out.png"
    assert main(["reshape-slim", "--image", str(src), "--out", str(out)]) == 1
    assert not out.exists()


def test_slim_refuses_out_of_range(tmp_path, fake_pose):
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose)
    assert main(["reshape-slim", "--image", str(src), "--out", str(tmp_path / "o.png"), "--arm", "0.5"]) == 2


def test_body_zone_mask_feeds_patch_crop(tmp_path, fake_pose):
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose); z = tmp_path / "zone.png"
    assert main(["body-zone", "--image", str(src), "--out", str(z)]) == 0
    m = cv2.imread(str(z), cv2.IMREAD_GRAYSCALE)
    assert m[600, 268] == 255 and m[380, 189] == 0
    assert main(["patch-crop", "--image", str(src), "--mask", str(z), "--aspect", "2:3", "--pad", "3",
                 "--target", "900", "--out", str(tmp_path / "p")]) == 0


def test_slim_shoulders_keeps_head_rows(tmp_path, fake_pose, capsys):
    src = tmp_path / "in.png"; cv2.imwrite(str(src), fake_pose); out = tmp_path / "out.png"
    assert main(["reshape-slim", "--image", str(src), "--out", str(out), "--arm", "1.0", "--hip", "1.0",
                 "--shoulder", "0.8"]) == 0
    rep = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rep["head_rows_changed_px"] == 0 and rep["changed_px"] > 0
    assert np.array_equal(cv2.imread(str(out))[:rep["face_rows"]], fake_pose[:rep["face_rows"]])
