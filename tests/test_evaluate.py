from emotion_retrieval.evaluate import paired_bootstrap, regressions


def saved(score):
    return {"taxonomies": {"ekman": {"methods": {"hybrid": {"macro_f1": score}}}}}


def test_gate_fails_only_beyond_the_tolerance():
    assert regressions(saved(0.495), saved(0.500), tolerance=0.01) == []
    assert len(regressions(saved(0.480), saved(0.500), tolerance=0.01)) == 1


def test_bootstrap_interval_is_zero_for_identical_predictions():
    y = ["a", "b"] * 20
    assert paired_bootstrap(y, y, y, rounds=20) == [0.0, 0.0]


def test_bootstrap_interval_is_positive_for_a_clear_win():
    y = ["a", "b"] * 50
    low, high = paired_bootstrap(y, y, ["a"] * 100, rounds=100)
    assert 0 < low <= high
