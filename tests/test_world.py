import numpy as np
import pytest

from socialsim import OddsRatio, Pipeline, World, equivalent_null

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


def test_sides_can_have_different_groups():
    world = World.create(["yes", "no"], [100], [0.3, 0.7], [0.5, 0.3, 0.2], target_groups=["X", "Y", "Z"])
    assert world.groups == (("yes", "no"), ("X", "Y", "Z"))
    assert world.expected().shape == (1, 2, 3)
    changed = world.with_odds_ratio("yes", "Y", 0.5, hold_target_totals=True)
    assert OddsRatio("yes", "Y", versus=("X",)).value(changed.expected(), world.groups) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="unknown pair"):
        world.with_odds_ratio("X", "yes", 2)


def test_an_odds_ratio_can_differ_between_strata(world):
    ratios = np.linspace(0.5, 2, 6)
    changed = world.with_odds_ratio("A", "C", ratios, hold_target_totals=True)
    before, after = PAIR.tables(world.expected(), world.groups), PAIR.tables(changed.expected(), world.groups)

    def odds_ratios(tables):
        return tables[:, 0, 0] * tables[:, 1, 1] / (tables[:, 0, 1] * tables[:, 1, 0])

    assert odds_ratios(after) == pytest.approx(ratios * odds_ratios(before))
    assert np.allclose(changed.expected().sum(1), world.expected().sum(1))
    with pytest.raises(ValueError, match="affinity must have shape"):
        world.with_affinity(np.ones((5, 3, 3)))


def test_equivalent_null_when_the_association_differs_between_strata(world):
    changed = world.with_odds_ratio("A", "C", np.linspace(0.5, 2, 6))
    null, pipe = equivalent_null(changed, Pipeline())
    assert np.allclose(pipe.expected(null.expected()), Pipeline().expected(changed.expected()))
    assert PAIR.value(null.expected(), null.groups) == pytest.approx(1)
