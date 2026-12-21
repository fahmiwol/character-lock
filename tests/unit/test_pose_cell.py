"""pose_cell: each reader is compared with its OWN frontal baseline and band (mixing them misplaces cells)."""
from character_lock.headpose import UP_BAND_CALIBRATED, UP_BAND_MPC, pose_cell

BANDS = {"full": UP_BAND_CALIBRATED, "mpc": UP_BAND_MPC}


def test_each_source_uses_its_own_baseline():
    base = {"full": 21.0, "mpc": 1.0}
    assert pose_cell(34.0, "full", base, BANDS)[1] == "atas"  # rel +13 > 11.5
    assert pose_cell(14.0, "mpc", base, BANDS)[1] == "atas"   # rel +13 > 11.4
    assert pose_cell(14.0, "full", base, BANDS)[1] == "datar"  # the same number on the full reader is level


def test_band_edges_and_flags():
    base = {"full": 0.0, "mpc": 0.0}
    rel, cell, edge = pose_cell(11.5, "full", base, BANDS)
    assert cell == "datar" and edge  # equal to the band is not above; within 3 deg is "tepi"
    assert pose_cell(11.6, "full", base, BANDS)[1] == "atas"
    assert pose_cell(-15.1, "mpc", base, BANDS)[1] == "bawah"
    assert pose_cell(30.0, "mpc", base, BANDS)[2] is False


def test_nothing_read_or_no_baseline_is_not_assessable():
    assert pose_cell(None, None, {"full": 0.0}, BANDS) == (None, None, None)
    assert pose_cell(10.0, "mpc", {"full": 0.0, "mpc": None}, BANDS) == (None, None, None)
