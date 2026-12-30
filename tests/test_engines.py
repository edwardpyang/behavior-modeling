"""The two engines must describe the same world."""

import numpy as np
import pytest
from scipy import stats

from observation_support import full_pipeline
from socialsim import ActorLabelError, AgentEngine, AggregateEngine, MissingLabel, Pipeline, Reporting, TargetLabelError, World

ENGINES = {
    "aggregate": AggregateEngine(),
    "agent": AgentEngine(agents_per_group=50),
    "agent, clustered": AgentEngine(agents_per_group=50, concentration=0.3, habit=0.6),
    "agent, clustered targets": AgentEngine(50, 0.3, 0.6, persistent="target"),
    "agent, same events each": AgentEngine(concentration=0.3, habit=0.6, events_per_person=4),
}


@pytest.mark.parametrize("name", ENGINES)
def test_engine_means_match_theory(world, name):
    pipe, r, n = full_pipeline(), np.random.default_rng(11), 1500
    draws = [ENGINES[name].draw(world, pipe, r) for _ in range(n)]
    mu = world.expected()
    for got, want in (
        (np.array([d.truth for d in draws]), mu),
        (np.array([d.recorded for d in draws]), pipe.expected(mu)),
    ):
        se = got.std(0, ddof=1) / n**0.5
        z = (got.mean(0) - want) / np.where(se > 0, se, 1)
        assert np.abs(z).max() < 5


def test_engines_have_the_same_spread_without_habit(world):
    pipe, r, n = full_pipeline(), np.random.default_rng(12), 1500
    want = pipe.expected(world.expected())
    for engine in (AggregateEngine(), AgentEngine(50, concentration=0.3)):
        x = np.array([engine.draw(world, pipe, r).recorded for _ in range(n)])
        # Poisson cells: (n-1) * var / mean is chi-square
        cells = want > 1
        stat = (n - 1) * x.var(0, ddof=1)[cells] / want[cells]
        assert stats.chi2.cdf(stat, n - 1).min() > 1e-5
        assert stats.chi2.sf(stat, n - 1).min() > 1e-5


def test_records_are_a_subset_of_truth(world):
    for engine in ENGINES.values():
        d = engine.draw(world, full_pipeline(), np.random.default_rng(1))
        assert (d.recorded.sum((1, 2)) <= d.truth.sum((1, 2))).all()


def test_people_stay_in_their_zone_and_group(world):
    for side in ("actor", "target"):
        e = AgentEngine(20, 0.5, 0.5, persistent=side)
        ev = e.draw(world, full_pipeline(), np.random.default_rng(2)).events
        assert ev is not None
        assert (ev["person"] // (20 * 3) == world.zones[ev["stratum"]]).all()
        assert (ev["person"] // 20 % 3 == ev[side]).all()


def test_low_concentration_means_more_repeats(world):
    def top_share(k):
        ev = AgentEngine(100, k).draw(world, full_pipeline(), np.random.default_rng(4)).events
        assert ev is not None
        c = np.sort(np.bincount(ev["person"]))[::-1]
        return c[: len(c) // 10].sum() / c.sum()

    assert top_share(0.2) > 0.4 > top_share(np.inf)


@pytest.mark.parametrize("name", ENGINES)
def test_engines_match_theory_when_the_sides_differ(name):
    world = World.create(
        ["yes", "no"], [300, 200], [[0.3, 0.7], [0.6, 0.4]], [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], zones=[0, 0], target_groups=["X", "Y", "Z"]
    ).with_odds_ratio("yes", "Z", 0.5)
    pipe = Pipeline(
        (
            Reporting(np.array([[[0.9, 0.5, 0.7], [0.6, 0.8, 0.9]], [[0.3, 0.9, 0.4], [0.8, 0.2, 0.6]]])),  # by stratum
            ActorLabelError(np.array([[[0.9, 0.1], [0, 1]], [[0.7, 0.3], [0, 1]], [[0.8, 0.2], [0.1, 0.9]]])),
            TargetLabelError(np.array([[0.9, 0.1, 0], [0, 1, 0], [0, 0.2, 0.8]])),
            MissingLabel(actor=0.1, target=np.array([[0, 0.1, 0.2], [0.3, 0, 0]])),
        )
    )
    r, n = np.random.default_rng(13), 1500
    got = np.array([ENGINES[name].draw(world, pipe, r).recorded for _ in range(n)])
    want = pipe.expected(world.expected())
    assert got.shape[1:] == want.shape == (2, 3, 4)
    se = got.std(0, ddof=1) / n**0.5
    z = (got.mean(0) - want) / np.where(se > 0, se, 1)
    assert np.abs(z).max() < 5


def test_events_per_person_is_the_same_in_every_group():
    world = World.create(["big", "small"], [900, 1800], [0.9, 0.1], [0.5, 0.5], zones=[0, 1])

    def events_each(engine):
        events = engine.draw(world, Pipeline(), np.random.default_rng(6)).events
        assert events is not None
        people = [np.unique(events["person"][events["actor"] == group]).size for group in (0, 1)]
        return np.bincount(events["actor"]) / people

    fixed = events_each(AgentEngine(agents_per_group=50))
    equal = events_each(AgentEngine(events_per_person=10))
    assert fixed[0] / fixed[1] > 5
    assert equal == pytest.approx([10, 10], rel=0.05)


@pytest.mark.parametrize("value", [0, -1, np.inf])
def test_events_per_person_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match="events_per_person"):
        AgentEngine(events_per_person=value)
