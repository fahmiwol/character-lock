"""CLI anatomy with an injected pose."""
import json
import cv2
import numpy as np
import pytest

import character_lock.marks as M
from character_lock.cli import main
from test_anatomy import body


@pytest.fixture
def fake(monkeypatch):
    m, kp = body()
    class FakePose:
        def __init__(self, *a, **k): pass
        def body(self, bgr): return kp, m
    monkeypatch.setattr(M, "Pose", FakePose)
    return m


def test_reports_ratios(tmp_path, fake, capsys):
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    assert main(["anatomy", str(p)]) == 0
    rep = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rep["D/H"] > 0 and "verdict" not in rep


def test_fail_band_exits_one(tmp_path, fake, capsys):
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    b = tmp_path / "b.json"; b.write_text(json.dumps({"D/H": {"pass": [0.5, 0.6], "edge": 0.01}}))
    assert main(["anatomy", str(p), "--bands", str(b)]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["verdict"] == "fail"


def test_pass_band_exits_zero(tmp_path, fake, capsys):
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    b = tmp_path / "b.json"; b.write_text(json.dumps({"knee_frac": {"pass": [0.7, 0.8], "edge": 0.01}}))
    assert main(["anatomy", str(p), "--bands", str(b)]) == 0


def test_empty_bands_file_does_not_exit_zero(tmp_path, fake, capsys):
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    b = tmp_path / "b.json"; b.write_text("{}")
    assert main(["anatomy", str(p), "--bands", str(b)]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["verdict"] == "unmeasurable"


def test_unmeasurable_band_does_not_exit_zero(tmp_path, fake, capsys):
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    b = tmp_path / "b.json"; b.write_text(json.dumps({"no_such_ratio": {"pass": [0, 1]}}))
    assert main(["anatomy", str(p), "--bands", str(b)]) == 1


def test_no_pose_with_bands_does_not_exit_zero(tmp_path, monkeypatch, capsys):
    class NoPose:
        def __init__(self, *a, **k): pass
        def body(self, bgr): return None
    monkeypatch.setattr(M, "Pose", NoPose)
    p = tmp_path / "a.png"; cv2.imwrite(str(p), np.zeros((10, 10, 3), np.uint8))
    b = tmp_path / "b.json"; b.write_text(json.dumps({"D/H": {"pass": [0, 1]}}))
    assert main(["anatomy", str(p), "--bands", str(b)]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["verdict"] == "unmeasurable"
