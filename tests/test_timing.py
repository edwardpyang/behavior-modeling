from dataclasses import replace

import numpy as np
import pytest

from socialsim import Dates, PairCell, PairRecords, Pairs, Reversed, rng

WINDOW = [0.5, 0.2, 0.1, 0.1, 0.1]
ERRORS = {
    "none": Dates(WINDOW),
    "followed": Dates(WINDOW, followed=0.2),
    "recall": Dates(WINDOW, recall=1.5),
    "traced": Dates(WINDOW, traced_from=-2),
    "heaped": Dates(WINDOW, heaped=0.3),
    "dropped": Dates(WINDOW, reversed=Reversed.DROPPED),
    "turned": Dates(WINDOW, reversed=Reversed.TURNED),
    "all": Dates(WINDOW, followed=0.1, recall=1.5, traced_from=-4, heaped=0.3, reversed=Reversed.TURNED),
}


def pairs(number=1, **changes):
    return replace(Pairs(-1.2, 2.2, 5.8, 3.7, number), **changes)


def marginal(cell, axis):
    """Mean over records of the first day (0) or the day of symptoms (2)."""
    records, days = cell.recorded(), np.array(cell.groups.targets, int)
    return records.sum(tuple({0, 1, 2} - {axis})) @ days / records.sum()


@pytest.mark.parametrize("name", ERRORS)
def test_draws_match_expected_records(name):
    cell = PairCell(pairs(400_000), ERRORS[name])
    expected, drawn = cell.recorded(), cell.draw(rng.stream(5, 0, name))
    assert drawn.sum() == pytest.approx(expected.sum(), rel=0.01)
    enough = expected > 20
    assert enough.sum() > 200
    misfit = ((drawn - expected)[enough] ** 2 / expected[enough]).mean()
    assert misfit < 1 + 5 * (2 / enough.sum()) ** 0.5


def test_symptoms_are_apart_by_the_two_means():
    assert marginal(PairCell(pairs()), 2) == pytest.approx(-1.2 + 5.8, abs=1e-6)
    assert marginal(PairCell(pairs()), 0) == pytest.approx(-1.2, abs=1e-6)


def test_truth_divides_the_day_of_symptoms_at_their_start():
    cell = PairCell(pairs(1000))
    truth = cell.truth()
    assert truth.sum() == pytest.approx(1000)
    assert truth[0].sum() / truth.sum() == pytest.approx(cell.pairs.share_before, abs=1e-9)
    zero = cell.groups.targets.index("0")
    assert np.all(truth[:, zero].sum(1) > 0)
    assert truth[0, zero + 1 :].sum() == pytest.approx(0, abs=1e-9)


def test_growth_matches_the_closed_form():
    # Infection is always late enough here that nobody infected falls ill first.
    growth, sd, shape, mean = 0.2, 1.0, 3.7, 5.8
    cell = PairCell(pairs(mean=9, sd=sd, incubation_mean=mean, incubation_shape=shape), Dates(followed=growth))
    # The model works in whole days, so this holds to within a few hundredths of one.
    assert marginal(cell, 0) == pytest.approx(9 - growth * sd**2, abs=0.03)
    gap = marginal(cell, 2) - marginal(cell, 0)
    assert gap == pytest.approx(shape / (shape / mean + growth), abs=0.05)


def test_growth_matches_a_simulated_calendar():
    """Infectors fall ill at a growing rate up to today, and a pair is seen once both are ill."""
    generator, growth, size, today = np.random.default_rng(1), 0.2, 600_000, 60
    chance = np.exp(growth * np.arange(today + 1))
    ill = generator.choice(today + 1, size, p=chance / chance.sum())
    time = generator.random(size) + generator.normal(-1.2, 2.2, size)
    onset = np.floor(time + generator.gamma(3.7, 5.8 / 3.7, size)).astype(int)
    seen = ill + onset <= today
    cell = PairCell(pairs(), Dates(followed=growth))
    assert seen.mean() == pytest.approx(cell.recorded().sum(), abs=0.004)
    assert np.floor(time[seen]).mean() == pytest.approx(marginal(cell, 0), abs=0.03)
    assert onset[seen].mean() == pytest.approx(marginal(cell, 2), abs=0.03)


def records(infected, onset, dates):
    """Return the records of one pair with known days, as {(first, last, onset): chance}."""
    days = np.arange(-8, 9)
    true = np.zeros((17, 17))
    true[infected + 8, onset - infected] = 1
    found = dates.expected(true, days)
    return {(int(f) - 8, int(f + w) - 8, int(o) - 8): round(float(found[f, w, o]), 6) for f, w, o in zip(*np.nonzero(found), strict=True)}


def test_records_of_one_pair_by_hand():
    assert records(-1, 3, Dates()) == {(-1, -1, 3): 1}
    assert records(-1, 3, Dates([0, 1])) == {(-2, -1, 3): 0.5, (-1, 0, 3): 0.5}
    # A window ends when the infected person falls ill, and starts no earlier than tracing.
    assert records(3, 3, Dates([0, 1])) == {(2, 3, 3): 0.5, (3, 3, 3): 0.5}
    assert records(-1, 3, Dates([0, 1], traced_from=-1)) == {(-1, -1, 3): 0.5, (-1, 0, 3): 0.5}
    assert records(-2, 3, Dates(traced_from=-1)) == {}
    assert records(-2, 3, Dates(heaped=0.25)) == {(-2, -2, 3): 0.75, (0, 0, 3): 0.25}
    assert records(-3, 3, Dates(heaped=0.25)) == {(-3, -3, 3): 1}
    assert records(-4, -1, Dates()) == {(-4, -4, -1): 1}
    assert records(-4, -1, Dates(reversed=Reversed.DROPPED)) == {}
    # The person who fell ill first is now called the infector, one day after being called infected.
    assert records(-4, -1, Dates(reversed=Reversed.TURNED)) == {(-3, -3, 1): 1}


def test_shared_events_leave_averages_alone_and_make_them_vary_more():
    def spread(together):
        cell = PairCell(pairs(60, together=together), Dates(WINDOW, recall=1))
        days = np.array(cell.groups.targets, int)
        means = [cell.draw(rng.stream(2, number, "draw", str(together))).sum((1, 2)) @ days / 60 for number in range(1500)]
        return np.mean(means), np.var(means)

    (alone, small), (shared, large) = spread(1), spread(3)
    assert shared == pytest.approx(alone, abs=0.05)
    assert large / small == pytest.approx(3, rel=0.2)


def test_pairs_from_one_event_share_every_error_but_the_incubation():
    cell = PairCell(pairs(3, together=3), Dates(recall=3))
    draws = [cell.draw(rng.stream(3, number, "draw")) for number in range(40)]
    assert all(np.count_nonzero(records.sum((1, 2))) == 1 for records in draws)
    assert any(np.count_nonzero(records.sum((0, 1))) > 1 for records in draws)


def test_pair_records_collect_equal_dates():
    found = PairRecords.create([-1, 0, -1], [2, 0, 2], [4, 5, 4])
    assert [column.tolist() for column in found] == [[-1, 0], [2, 0], [4, 5], [2, 1]]


@pytest.mark.parametrize("dates", [([1], [0], [3]), ([0], [4], [3]), ([0.5], [1], [3]), ([], [], []), ([0, 1], [1], [3])])
def test_impossible_dates_are_refused(dates):
    with pytest.raises(ValueError):
        PairRecords.create(*dates)


@pytest.mark.parametrize("wrong", [{"sd": 0}, {"incubation_mean": -1}, {"mean": np.nan}, {"pairs": 0}, {"together": 0}])
def test_impossible_pairs_are_refused(wrong):
    with pytest.raises(ValueError):
        pairs(**wrong)


@pytest.mark.parametrize("wrong", [{"window": [0.5]}, {"heaped": 2}, {"followed": -1}, {"recall": -1}, {"reversed": "sideways"}])
def test_impossible_errors_are_refused(wrong):
    with pytest.raises(ValueError):
        replace(Dates(), **wrong)
