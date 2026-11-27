import numpy as np
import pytest
from core.distances import pairwise_distances


@pytest.mark.parametrize("metric,plain", [("L1", 7), ("L2", 5), ("L∞", 4)])
def test_formulas(metric, plain):
    assert pairwise_distances([[0, 0]], [[3, 4]], metric)[0, 0] == pytest.approx(plain)
    assert pairwise_distances([[0, 0]], [[3, 4]], metric, [3, .5])[0, 0] == pytest.approx(
        {"L1": 11, "L2": np.sqrt(35), "L∞": 9}[metric])


@pytest.mark.parametrize("metric", ["L1", "L2", "L∞"])
def test_zero_feature_and_bad_weights(metric):
    assert pairwise_distances([[0, 0]], [[3, 99]], metric, [1, 0])[0, 0] == 3
    for weights in ([0, 0], [-1, 1], [np.nan, 1], [1]):
        with pytest.raises(ValueError):
            pairwise_distances([[0, 0]], [[3, 4]], metric, weights)


def test_overflow_has_clear_error():
    with pytest.raises(ValueError, match="Переполнение"):
        pairwise_distances([[1e300]], [[0]], "L2")
