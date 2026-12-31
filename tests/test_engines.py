"""The two engines must describe the same world."""

import warnings
from itertools import permutations

import numpy as np
import pytest
from scipy import stats

from observation_support import full_pipeline
from socialsim import (
    ActorLabelError,
    AgentEngine,
    AggregateEngine,
    Analysis,
    Cell,
    Experiment,
    MissingLabel,
    OddsRatio,
    Pipeline,
    Reporting,
    TargetLabelError,
    World,
)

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


# Exposure to three groups in two strata that share people. The mix changes, so which events of one person agree matters.
MIX = np.array([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]])
NAMES = ("x", "y", "z")


def shared_people(side, order=(0, 1, 2), zones=1, mix=MIX, events=100.0):
    """Return a world with no association whose consecutive strata share people. ``side`` is the one that persists."""
    names, varying = [NAMES[index] for index in order], np.tile(mix[:, list(order)], (zones, 1))
    zone, even = np.repeat(np.arange(zones), len(mix)), [0.5, 0.5]
    if side == "actor":
        return World.create(["a", "b"], [2 * events] * len(zone), even, varying, zones=zone, target_groups=names)
    return World.create(names, [2 * events] * len(zone), varying, even, zones=zone, target_groups=["a", "b"])


def drawn_events(engine, world, seed):
    events = engine.draw(world, Pipeline(), np.random.default_rng(seed)).events
    assert events is not None
    return events


def chance_of_agreeing(first, second):
    """Return the chance that one person's habit picks each group in both strata.

    A Gumbel draw is minus the log of an exponential one, E. Group j wins both strata when E[k] >= E[j] * m[k] for
    every other k, where m[k] is the larger of the two ratios of k's chance to j's. Averaging exp(-E[j] * sum(m[k]))
    over E[j] gives 1 / (1 + sum(m[k])).
    """
    return np.array([1 / np.maximum(first / first[j], second / second[j]).sum() for j in range(len(first))])


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("side", ["actor", "target"])
def test_how_often_a_habit_agrees_does_not_depend_on_the_order_of_groups(side, order):
    zones = 20_000
    engine = AgentEngine(agents_per_group=1, habit=1, persistent=side)
    events = drawn_events(engine, shared_people(side, order, zones, events=8), seed=21)
    chosen = np.full((2, 2 * zones), -1)
    chosen[events["stratum"] % 2, events["person"]] = events["target" if side == "actor" else "actor"]
    both = (chosen >= 0).all(0)
    assert both.sum() > 39_000
    found = np.array([(both & (chosen == index).all(0)).sum() for index in range(3)]) / both.sum()
    want = chance_of_agreeing(*MIX)[list(order)]
    assert np.abs(found - want).max() < 4.5 * (0.25 / both.sum()) ** 0.5


def test_false_positives_do_not_depend_on_the_order_of_groups():
    # With a habit read off a cumulative distribution, these were 58% and 78%.
    cells = {str(order): Cell(shared_people("actor", order, events=100), engine=AgentEngine(20, 0.3, 1)) for order in ((0, 1, 2), (1, 0, 2))}
    first, second = Experiment(cells, {"y": Analysis(OddsRatio("a", "y"))}, 1500, seed=1).run().summary()
    assert abs(first.rejection - second.rejection) < 4 * np.hypot(first.rejection_mcse, second.rejection_mcse)
    assert first.rejection > 0.4


@pytest.mark.parametrize("habit", [0, 0.5, 1])
@pytest.mark.parametrize("side", ["actor", "target"])
def test_habits_keep_each_events_chances(side, habit):
    # One group is absent from one stratum, and the third stratum has no events at all.
    mix, zones = np.array([[0.7, 0.3, 0], [0.2, 0.3, 0.5], [0, 0, 0]]), 4_000
    world = shared_people(side, zones=zones, mix=mix, events=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        truth = AgentEngine(3, 0.5, habit, side).draw(world, Pipeline(), np.random.default_rng(22)).truth
    counts, want = truth.reshape(zones, 3, *truth.shape[1:]), world.expected()[:3]
    assert (counts[:, want == 0] == 0).all()
    error = counts.std(0, ddof=1) / zones**0.5
    assert np.abs((counts.mean(0) - want)[want > 0] / error[want > 0]).max() < 4.5


def test_one_person_follows_one_habit_within_a_stratum():
    events = drawn_events(AgentEngine(agents_per_group=1, habit=1), shared_people("actor", zones=500), seed=23)
    pairs = events["person"] * 2 + events["stratum"] % 2
    assert len(np.unique(pairs * 3 + events["target"])) == len(np.unique(pairs))
