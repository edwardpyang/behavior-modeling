import numpy as np
import pytest

from socialsim import OddsRatio, World

PAIR = OddsRatio("A", "C", versus=("A",))


def test_an_odds_ratio_adds_events_unless_target_totals_are_held(world):
    before = world.expected().sum(1)
    free = world.with_odds_ratio("A", "C", 2.0)
    held = world.with_odds_ratio("A", "C", 2.0, hold_target_totals=True)
    assert (free.expected().sum(1)[:, 2] > before[:, 2]).all()
    assert np.allclose(held.expected().sum(1), before)


def test_holding_totals_gives_the_same_odds_ratio(world):
    start = PAIR.value(world.expected(), world.groups)
    for hold in (False, True):
        changed = world.with_odds_ratio("A", "C", 2.0, hold_target_totals=hold)
        assert PAIR.value(changed.expected(), world.groups) == pytest.approx(2 * start)


def test_holding_totals_keeps_empty_strata_empty():
    world = World.create(["A", "B"], [10, 10], [[1, 0], [0.5, 0.5]], [[1, 0], [0.5, 0.5]])
    held = world.with_odds_ratio("A", "B", 3.0, hold_target_totals=True)
    assert np.allclose(held.expected().sum(1), world.expected().sum(1))


def test_totals_that_cannot_be_held_are_rejected():
    world = World.create(["A", "B"], [10], [1, 0], [0.5, 0.5])
    with pytest.raises(ValueError, match="cannot hold target totals"):
        world.with_odds_ratio("A", "B", 0.0, hold_target_totals=True)


def test_null_from_counts_keeps_the_margins():
    counts = np.random.default_rng(0).poisson(4, (30, 3, 3))
    expected = World.null_from_counts(["A", "B", "C"], counts).expected()
    assert np.allclose(expected.sum(1), counts.sum(1))
    assert np.allclose(expected.sum(2), counts.sum(2))
