from itertools import combinations

import numpy as np
import pytest
from comparisons import match_totals, uneven_activity

from socialsim.network import Network
from socialsim.rng import stream


def test_uneven_activity_has_the_right_mean_and_spread():
    weights = uneven_activity(200_000, 0.5, stream(1, 0, "activity"))
    assert weights.mean() == pytest.approx(1, abs=0.02)
    assert weights.var() == pytest.approx(2, rel=0.05)
    assert uneven_activity(10_000, 0.001, stream(1, 0, "activity")).min() > 0


def test_totals_are_matched_and_the_rest_is_reported():
    group = np.array([0] * 12 + [1] * 9 + [2])
    chance = np.array([[0.2, 0, 0.3], [0, 1, 0.05], [0.3, 0.05, 0.4]])
    network = Network(("a", "b", "c"), group, np.ones((2, 22), bool), chance)
    weights = uneven_activity(22, 0.5, stream(2, 0, "activity"))
    matched, unmatched = match_totals(network, weights)
    assert unmatched == [("c", "c")]
    assert matched.probability[0, 1] == 0
    assert matched.probability[1, 1] == 1
    total = np.zeros((3, 3))
    for left, right in combinations(range(22), 2):
        odds = np.float64(matched.probability[group[left], group[right]])
        odds = odds / (1 - odds) * weights[left] * weights[right] if odds < 1 else 1e300
        total[group[left], group[right]] += odds / (1 + odds)
    assert total == pytest.approx(np.array([[66 * 0.2, 0, 12 * 0.3], [0, 36, 9 * 0.05], [0, 0, 0]]))


def test_people_who_come_and_go_are_not_matched():
    here = np.ones((2, 4), bool)
    here[1, 0] = False
    with pytest.raises(ValueError, match="always present"):
        match_totals(Network(("a",), np.zeros(4, int), here, np.array([[0.5]])), np.ones(4))
