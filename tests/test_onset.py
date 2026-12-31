import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

from socialsim import (
    Analysis,
    AskedOfPairs,
    Cell,
    Dates,
    Experiment,
    MeanIncubation,
    OddsRatio,
    PairCell,
    PairRecords,
    Pairs,
    ShareBefore,
    World,
    fit_times,
    free_profile,
    joint_fit,
    onset,
    rng,
    share_bounds,
    window_end,
    window_middle,
    window_start,
)

WINDOW = [0.5, 0.2, 0.1, 0.1, 0.1]
QUESTIONS = {"share": ShareBefore(), "incubation": MeanIncubation()}
# Ten made-up pairs: first and last day of the window, and day of symptoms.
MADE_UP = PairRecords.create([-3, -3, -1, -1, 0, 0, 0, 1, -2, -4], [-3, -1, 0, 3, 0, 0, 2, 2, -2, 1], [2, 4, 5, 6, 4, 5, 6, 7, 1, 3])


def recorded(cell, question, method=joint_fit):
    return Analysis(question, method).recorded(cell.recorded(), cell.groups)


@pytest.mark.parametrize("name", QUESTIONS)
def test_joint_fit_finds_the_truth_in_unlimited_records(name):
    for mean, sd in ((-1.2, 2.2), (0.5, 1.5)):
        cell = PairCell(Pairs(mean, sd, 5.8, 3.7, 100), Dates(WINDOW))
        assert recorded(cell, QUESTIONS[name]) == pytest.approx(QUESTIONS[name].value(cell.truth(), cell.groups), abs=2e-3)


def test_true_values_come_from_true_times():
    cell = PairCell(Pairs(-1.2, 2.2, 5.8, 3.7, 100), Dates(WINDOW, followed=0.2, recall=1))
    assert QUESTIONS["share"].value(cell.truth(), cell.groups) == pytest.approx(stats.norm.cdf(1.2 / 2.2), abs=1e-6)
    assert QUESTIONS["incubation"].value(cell.truth(), cell.groups) == pytest.approx(5.8, abs=1e-6)


def test_intervals_hold_the_truth():
    cell = PairCell(Pairs(-1.2, 2.2, 5.8, 3.7, 93), Dates(WINDOW))
    results = Experiment({"pairs": cell}, {name: Analysis(question) for name, question in QUESTIONS.items()}, 300, seed=4).run()
    for row in results.summary():
        assert row.failed == row.no_error == 0
        assert 0.91 < row.coverage < 0.985
        assert abs(row.bias) < 0.04


def test_intervals_are_too_narrow_when_pairs_share_events():
    cell = PairCell(Pairs(-1.2, 2.2, 5.8, 3.7, 93, together=4), Dates(WINDOW))
    row = Experiment({"pairs": cell}, {"share": Analysis(ShareBefore())}, 200, seed=4).run().summary()[0]
    assert row.coverage < 0.85


def test_late_tracing_and_growth_push_in_opposite_directions():
    world = Pairs(-1.2, 2.2, 5.8, 3.7, 100)
    late, growing = (recorded(PairCell(world, dates), ShareBefore()) for dates in (Dates(WINDOW, traced_from=-2), Dates(WINDOW, followed=0.2)))
    assert late < world.share_before - 0.1 < world.share_before + 0.1 < growing


def test_likelihood_is_that_of_the_records():
    """Compare with chances counted in simulated pairs."""
    fit = fit_times(MADE_UP)
    generator, size = np.random.default_rng(2), 4_000_000
    time = generator.random(size) + generator.normal(fit.mean, fit.sd, size)
    onset = np.floor(time + generator.gamma(fit.incubation_shape, fit.incubation_mean / fit.incubation_shape, size))
    day = np.floor(time)
    first, last, ill, count = MADE_UP
    chance = [((day >= f) & (day <= e) & (onset == o)).mean() for f, e, o in zip(first, last, ill, strict=True)]
    assert fit.log_likelihood == pytest.approx(count @ np.log(chance), abs=0.05)


def test_fit_recovers_the_times_that_made_the_records():
    best = fit_times(MADE_UP)
    drawn = PairCell(Pairs(best.mean, best.sd, best.incubation_mean, best.incubation_shape, 5000), Dates(WINDOW))
    counts = drawn.draw(rng.stream(1, 0, "draw"))
    again = fit_times(ShareBefore().tables(counts, drawn.groups).records)
    assert again.share_before == pytest.approx(best.share_before, abs=0.03)
    assert again.incubation_mean == pytest.approx(best.incubation_mean, rel=0.05)


def test_one_day_for_each_infection_by_hand():
    def share(method):
        return method(AskedOfPairs(MADE_UP, ShareBefore())).value

    assert [share(method) for method in (window_start, window_middle, window_end)] == pytest.approx([0.6, 0.5, 0.3])
    incubation = window_end(AskedOfPairs(MADE_UP, MeanIncubation()))
    days = np.array([5, 5, 5, 3, 4, 5, 4, 5, 3, 2])
    assert incubation.value == pytest.approx(days.mean())
    assert incubation.se == pytest.approx(days.std(ddof=1) / 10**0.5 / days.mean())


def test_bounds_by_hand():
    # Three windows end before day 0. One starts after it.
    assert share_bounds(MADE_UP) == pytest.approx((0.3, 0.9))


def test_free_profile_by_hand():
    exact = PairRecords.create([-2, -2, 0, 1], [-2, -2, 0, 1], [3, 4, 5, 6])
    profile = free_profile(exact)
    assert [profile.between(day, day) for day in (-2, -1, 0, 1)] == pytest.approx([0.5, 0, 0.25, 0.25], abs=1e-6)
    # Known days pull an uncertain one toward the day that they share.
    pulled = free_profile(PairRecords.create([0] * 9 + [-1], [0] * 9 + [0], [5] * 10))
    assert pulled.between(0, 0) > 0.99


def test_free_profile_is_at_least_as_likely_as_any_curve():
    assert free_profile(MADE_UP).log_likelihood > fit_times(MADE_UP).log_likelihood


def test_sparse_or_uninformative_pairs_have_no_estimate():
    empty = PairRecords(*[np.zeros(0, int)] * 4)
    same = PairRecords.create([-1] * 5, [-1] * 5, [4] * 5)
    for records in (empty, same):
        assert np.isnan(joint_fit(AskedOfPairs(records, ShareBefore())).point)
    assert np.isnan(window_start(AskedOfPairs(same, ShareBefore())).point)  # All before: the logit is infinite.


def test_a_search_that_stops_early_is_not_an_estimate(monkeypatch):
    def hurried(loss, start, method, options):
        return minimize(loss, start, method=method, options=options | {"maxiter": 1})

    assert np.isfinite(fit_times(MADE_UP).mean)
    monkeypatch.setattr(onset, "minimize", hurried)
    assert np.isnan(fit_times(MADE_UP).mean)


def test_records_alone_do_not_answer():
    cell = PairCell(Pairs(-1.2, 2.2, 5.8, 3.7, 100))
    with pytest.raises(TypeError, match="method"):
        ShareBefore().value(cell.recorded(), cell.groups)
    world = Cell(World.create(["A", "B"], 10, [0.5, 0.5], [0.5, 0.5]))
    with pytest.raises(TypeError, match="PairCell"):
        ShareBefore().tables(world.recorded(), world.groups)
    with pytest.raises(TypeError):
        MeanIncubation().value(world.truth(), world.groups)


def test_recorded_is_unchanged_for_questions_that_records_answer():
    world = Cell(World.create(["A", "B"], 10, [0.5, 0.5], [0.5, 0.5]).with_odds_ratio("A", "B", 2))
    question = OddsRatio("A", "B")
    assert Analysis(question).recorded(world.recorded(), world.groups) == question.value(world.recorded(), world.groups)
