import numpy as np
from character_lock.headpose import angles_from_matrix, pitch_cell


def rot_x(d):
    a = np.radians(d); return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(d):
    a = np.radians(d); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_angles_round_trip():
    p, y, r = angles_from_matrix(rot_x(20))
    assert abs(p - 20) < 1e-6 and abs(y) < 1e-6
    p, y, r = angles_from_matrix(rot_y(-35))
    assert abs(y + 35) < 1e-6 and abs(p) < 1e-6


def test_pitch_is_relative_to_the_character_baseline():
    base = 21.0                                   # measured median of frontal lock references
    assert pitch_cell(24.0, base) == "datar"      # looks up into a high camera: still frontal
    assert pitch_cell(-28.2, base) == "bawah"     # clear from-below shot
    assert pitch_cell(45.0, base) == "atas"


def test_calibrated_upper_band_is_separate_from_the_lower_band():
    # Calibrated on AFLW2000-3D (2026-12-21): the estimator under-reads camera-above tilt (slope ~0.79),
    # so a true 15 deg from above reads about +11.5. The lower side reads true (slope ~1.06).
    from character_lock.headpose import UP_BAND_CALIBRATED
    base = 21.0
    assert pitch_cell(base + 12.0, base, band_up=UP_BAND_CALIBRATED) == "atas"
    assert pitch_cell(base + 12.0, base) == "datar"             # default behaviour unchanged
    assert pitch_cell(base - 12.0, base, band_up=UP_BAND_CALIBRATED) == "datar"   # lower band still 15
    assert pitch_cell(base - 16.0, base, band_up=UP_BAND_CALIBRATED) == "bawah"
    assert 11.0 <= UP_BAND_CALIBRATED <= 12.0
