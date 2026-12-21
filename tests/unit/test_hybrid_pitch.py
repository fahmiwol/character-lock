"""hybrid_pitch with fake readers (no models): the full-image reading is used only for exactly one face."""
import pytest

from character_lock import cli
from character_lock.headpose import hybrid_pitch


class Fake:
    def __init__(self, poses):
        self._poses = poses
        self.calls = 0

    def poses(self, bgr):
        self.calls += 1
        return self._poses


def test_no_face_on_full_image_falls_back_to_crop():
    crop = Fake([(30.0, 1.0, 0.0)])
    assert hybrid_pitch(None, Fake([]), crop) == (30.0, "mpc")
    assert crop.calls == 1


def test_one_face_uses_full_image_and_never_calls_crop():
    crop = Fake([(30.0, 1.0, 0.0)])
    assert hybrid_pitch(None, Fake([(12.0, 0.0, 0.0)]), crop) == (12.0, "full")
    assert crop.calls == 0


def test_two_faces_do_not_use_the_full_image_reading():
    pitch, src = hybrid_pitch(None, Fake([(12.0, 0.0, 0.0), (40.0, 0.0, 0.0)]), Fake([(25.0, 0.0, 0.0)]))
    assert (pitch, src) == (25.0, "mpc")


def test_empty_crop_gives_nothing():
    assert hybrid_pitch(None, Fake([]), Fake([])) == (None, None)
    assert hybrid_pitch(None, Fake([]), None) == (None, None)


def test_pose_command_defaults_to_the_full_reader(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_pose", lambda a: seen.append(a) or 0)
    cli.main(["pose", "t.png", "--models", "m", "--frontal", "f"])
    assert seen[-1].reader == "full" and seen[-1].band_up is None and seen[-1].band_up_mpc is None
    cli.main(["pose", "t.png", "--models", "m", "--reader", "hybrid", "--frontal", "f"])
    assert seen[-1].reader == "hybrid"
    with pytest.raises(SystemExit):
        cli.main(["pose", "t.png", "--models", "m", "--reader", "crop", "--frontal", "f"])
