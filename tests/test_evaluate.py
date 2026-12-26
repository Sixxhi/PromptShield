import math

from promptshield.evaluate import choose_threshold, metrics_at


def test_threshold_boundary_counts_as_flagged():
    m = metrics_at([1, 0], [0.5, 0.49], 0.5)
    assert m["tp"] == 1 and m["fp"] == 0 and m["tn"] == 1


def test_undefined_precision_is_nan_not_zero():
    m = metrics_at([1, 0], [0.1, 0.2], 0.9)  # nothing predicted positive
    assert math.isnan(m["precision"]) and m["recall"] == 0.0


def test_choose_threshold_prefers_higher_on_tie():
    t = choose_threshold([0, 1, 1], [0.1, 0.6, 0.8])
    assert t == 0.6
    assert metrics_at([0, 1, 1], [0.1, 0.6, 0.8], t)["f1"] == 1.0
