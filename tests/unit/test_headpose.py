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
