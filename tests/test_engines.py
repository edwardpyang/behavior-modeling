"""The two engines must describe the same world."""

import numpy as np
import pytest
from scipy import stats

from observation_support import full_pipeline
from socialsim import AgentEngine, AggregateEngine

ENGINES = {
    "aggregate": AggregateEngine(),
    "agent": AgentEngine(agents_per_group=50),
    "agent, clustered": AgentEngine(agents_per_group=50, concentration=0.3, habit=0.6),
    "agent, clustered targets": AgentEngine(50, 0.3, 0.6, persistent="target"),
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
