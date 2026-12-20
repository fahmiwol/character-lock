from character_lock.view import angles, cell, coverage

FRONT = [(40, 40), (60, 40), (50, 50), (42, 60), (58, 60)]
TURNED = [(40, 40), (60, 40), (59, 50), (47, 60), (61, 60)]     # nose pushed to image right


def test_front_face_is_front_level():
    y, p = angles(FRONT)
    assert abs(y) < 0.05 and 0.45 < p < 0.55 and cell(y, p) == "depan/datar"


def test_turned_face_moves_to_three_quarter():
    y, p = angles(TURNED)
    assert y > 0.35 and cell(y, p).startswith("34-kiri-gambar")


def test_looking_down_raises_pitch():
    down = [(40, 40), (60, 40), (50, 56), (42, 62), (58, 62)]
    assert cell(*angles(down)).endswith("/bawah")


def test_coverage_reports_empty_cells():
    grid, gaps = coverage(["depan/datar"] * 5 + ["34-kiri-gambar/datar"])
    assert grid["depan/datar"] == 5 and "depan/datar" not in gaps
    assert "34-kiri-gambar/datar" in gaps and "profil-kanan-gambar/datar" in gaps
    assert len(grid) == 15
