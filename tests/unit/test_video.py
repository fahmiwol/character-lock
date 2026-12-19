from character_lock.video import judge_series


def test_steady_clip_passes():
    v = judge_series([0.7, 0.72, None, 0.69, 0.71], threshold=0.65, low=0.55)
    assert v["pass"] and v["longest_low_run"] == 0


def test_drifting_stretch_fails_even_with_good_median():
    v = judge_series([0.8, 0.8, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 0.8], threshold=0.65, low=0.55)
    assert v["median"] >= 0.65 and not v["pass"] and v["longest_low_run"] == 3


def test_no_face_run_does_not_break_or_count_as_low():
    v = judge_series([0.5, None, 0.5, None, 0.8, 0.8, 0.8], threshold=0.65, low=0.55)
    assert v["longest_low_run"] == 2 and v["pass"]


def test_mostly_faceless_clip_cannot_pass():
    assert not judge_series([None] * 8 + [0.9, 0.9], threshold=0.65, low=0.55)["pass"]


def test_p10_rule_catches_frequent_dips_with_good_median():
    s = [0.7, 0.3, 0.7, 0.3, 0.7, 0.7, 0.3, 0.7, 0.7, 0.7]
    assert judge_series(s, 0.55, 0.45, p10_min=0.45)["pass"] is False
    assert judge_series(s, 0.55, 0.45)["pass"] is True   # without p10 these isolated dips slip through
