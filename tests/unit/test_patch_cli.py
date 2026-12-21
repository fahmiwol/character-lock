"""CLI round trip: patch-crop -> (fake editor) -> patch-stitch; the stitched file is byte-identical outside the zone."""
import json

import cv2
import numpy as np

from character_lock.cli import main
from character_lock.face import read_image


def test_cli_round_trip_and_refusal(tmp_path, capsys):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (600, 400, 3), dtype=np.uint8); img[200:420, 120:280] = (150, 175, 225)
    base = tmp_path / "base.png"; cv2.imwrite(str(base), img)
    d = tmp_path / "patch"
    assert main(["patch-crop", "--image", str(base), "--box", "150,240,250,380", "--shape", "triangle",
                 "--aspect", "1:1", "--target", "512", "--out", str(d)]) == 0
    spec = json.load(open(d / "spec.json", encoding="utf-8"))
    crop = cv2.imread(str(d / "crop.png"))
    for y in range(100, 400, 30):                                  # the "editor" draws ink lines in the crop
        crop[y:y + 3, 150:360] = (60, 60, 70)
    edited = tmp_path / "edited.png"; cv2.imwrite(str(edited), crop)
    out = tmp_path / "out.png"
    assert main(["patch-stitch", "--spec", str(d / "spec.json"), "--edited", str(edited), "--out", str(out)]) == 0
    rep = json.load(open(tmp_path / "out.patch.json", encoding="utf-8"))
    assert rep["outside_changed_px"] == 0 and rep["inside_mean_abs"] > 1
    assert rep["ink_after"]["ink_edges"] > rep["ink_before"]["ink_edges"]
    res = read_image(str(out)); zone = cv2.imread(str(d / "zone_mask.png"), cv2.IMREAD_GRAYSCALE)
    far = np.ones(zone.shape, bool); x0, y0, x1, y1 = spec["box"]; far[y0:y1, x0:x1] = False
    assert np.array_equal(res[far], read_image(str(base))[far])
    other = tmp_path / "other.png"; img2 = img.copy(); img2[0, 0] ^= 1; cv2.imwrite(str(other), img2)
    try:
        main(["patch-stitch", "--spec", str(d / "spec.json"), "--edited", str(edited), "--out", str(tmp_path / "x.png"),
              "--base", str(other)])
        raise AssertionError("stitch onto another base must be refused")
    except ValueError as e:
        assert "base" in str(e)


def _setup(tmp_path):
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (600, 400, 3), dtype=np.uint8); img[200:420, 120:280] = (150, 175, 225)
    base = tmp_path / "base.png"; cv2.imwrite(str(base), img)
    d = tmp_path / "patch"
    assert main(["patch-crop", "--image", str(base), "--box", "150,240,250,380", "--out", str(d)]) == 0
    edited = tmp_path / "edited.png"; cv2.imwrite(str(edited), cv2.imread(str(d / "crop.png")))
    return d, edited


def test_cli_exit_code_clean_is_zero(tmp_path):
    d, edited = _setup(tmp_path)
    assert main(["patch-stitch", "--spec", str(d / "spec.json"), "--edited", str(edited), "--out", str(tmp_path / "o.png")]) == 0


def test_cli_exit_code_is_one_when_a_pixel_outside_the_zone_changed(tmp_path, monkeypatch):
    import character_lock.patch as P
    d, edited = _setup(tmp_path)
    real = P.stitch
    def leaky(base, *a, **k):
        out = real(base, *a, **k); out[3, 3] ^= 5; return out
    monkeypatch.setattr(P, "stitch", leaky)
    assert main(["patch-stitch", "--spec", str(d / "spec.json"), "--edited", str(edited), "--out", str(tmp_path / "o.png")]) == 1


def test_cli_exit_code_is_one_when_the_report_has_an_error(tmp_path, monkeypatch):
    import character_lock.face as F
    d, edited = _setup(tmp_path)
    out_path = str(tmp_path / "o.png"); real = F.read_image
    def bad_readback(p):
        img = real(p)
        if p == out_path:
            img = img.copy(); img[0, 0] ^= 1                       # written file does not read back identical
        return img
    monkeypatch.setattr(F, "read_image", bad_readback)
    assert main(["patch-stitch", "--spec", str(d / "spec.json"), "--edited", str(edited), "--out", out_path]) == 1
