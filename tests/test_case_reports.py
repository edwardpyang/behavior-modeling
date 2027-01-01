from dataclasses import replace

import numpy as np
import pytest

from socialsim import (
    Analysis,
    Course,
    DailyGrowth,
    Dated,
    EarlyInfections,
    Epidemic,
    EpidemicCell,
    Experiment,
    GrowthFit,
    InfectionsFit,
    Network,
    Reports,
    rng,
)

COURSE = Course(incubation_mean=5.8, incubation_shape=3.7, peak=-1, sd=2.2, risk=0.035)
DELAY = (0.1, 0.3, 0.3, 0.2, 0.1)


def crowd(people, days, contacts=10):
    return Network(("all",), np.zeros(people, int), np.ones((days, people), bool), np.array([[contacts / (people - 1)]]))


DAYS = 28
LARGE = Epidemic(crowd(50_000, DAYS), COURSE, 40)
REPORTS = {
    "everything": Reports(),
    "few": Reports(share=0.3),
    "late": Reports(delay=DELAY),
    "more each day": Reports(share=np.linspace(0.1, 0.5, DAYS), delay=DELAY),
    "by symptoms": Reports(share=0.5, delay=DELAY, dated=Dated.SYMPTOMS),
}


@pytest.mark.parametrize("name", REPORTS)
def test_average_counts_match_recorded_before_people_run_out(name):
    cell = EpidemicCell(LARGE, REPORTS[name])
    drawn = np.array([cell.draw(rng.stream(1, number, "draw")) for number in range(100)])
    # First cases are typical here, because everyone is alike. About 2% have been infected in the end.
    weeks = drawn.reshape(100, 4, 7).sum(2)
    expected = cell.recorded().reshape(4, 7).sum(1)
    error = weeks.std(0, ddof=1) / 100**0.5
    assert np.all(np.abs(weeks.mean(0) - expected) < 4 * error + 0.03 * expected)
    assert expected.min() > 0


def test_counts_of_a_few_cases_by_hand():
    # Cases by day of symptoms and day of report.
    table = np.zeros((5, 5))
    table[0, 1], table[1, 1], table[1, 3], table[3, 3], table[2, 4] = 2, 1, 4, 1, 3

    def show(**changes):
        return Reports(**changes).records(table).tolist()

    assert show() == [0, 3, 0, 5, 3]
    assert show(dated=Dated.SYMPTOMS) == [2, 5, 3, 1, 0]
    # Read on day 3, when the fourth report comes in: the three cases of day 2 are not known yet.
    assert show(until=4)[:4] == [0, 3, 0, 5]
    assert np.isnan(show(until=4)[4])
    assert show(until=4, dated=Dated.SYMPTOMS)[:4] == [2, 5, 0, 1]
    # The third report comes in on day 1, together with two others.
    assert show(until=3)[:2] == [0, 3]
    assert np.isnan(show(until=3)[2:]).all()
    assert show(until=100) == show()


@pytest.mark.parametrize("dated", Dated)
def test_the_share_is_that_on_the_day_of_report(dated):
    """Reports come three days after symptoms, and none before day 20."""
    cell = EpidemicCell(LARGE, Reports(np.arange(DAYS) >= 20, (0, 0, 0, 1), dated))
    first = 20 if dated is Dated.REPORT else 17
    last = DAYS if dated is Dated.REPORT else DAYS - 3
    for counts in (cell.recorded(), cell.draw(rng.stream(1, 0, "draw"))):
        assert np.all(counts[:first] == 0)
        assert np.all(counts[first:last] > 0)
        assert np.all(counts[last:] == 0)


def test_a_constant_share_changes_no_growth():
    """Growth in expected counts is that of infections once the first cases have faded."""
    truth = np.log(DailyGrowth().value(LARGE.early(), EpidemicCell(LARGE).groups))
    for reports in (Reports(), Reports(share=0.2, delay=DELAY), Reports(share=0.2, delay=DELAY, dated=Dated.SYMPTOMS)):
        epidemic = replace(LARGE, network=crowd(50_000, 120))
        counts = EpidemicCell(epidemic, reports).recorded()
        assert np.log(counts[100] / counts[80]) / 20 == pytest.approx(truth, abs=1e-6)


def test_each_way_of_reporting_moves_growth_as_known():
    question, days = DailyGrowth(), 60
    epidemic = Epidemic(crowd(50_000, days), COURSE, 10)

    def recorded(reports, method=None):
        cell = EpidemicCell(epidemic, reports)
        return np.log(Analysis(question, method or GrowthFit()).recorded(cell.recorded(), cell.groups))

    truth = np.log(question.value(epidemic.early(), EpidemicCell(epidemic).groups))
    latest = GrowthFit(days=14, latest=True)
    assert recorded(Reports(share=0.3, delay=DELAY)) == pytest.approx(truth, abs=0.01)
    assert recorded(Reports(share=np.linspace(0.1, 0.4, days), delay=DELAY)) > truth + 0.015
    assert recorded(Reports(share=0.3, delay=DELAY, until=100), latest) == pytest.approx(truth, abs=0.01)
    assert recorded(Reports(share=0.3, delay=DELAY, dated=Dated.SYMPTOMS, until=100), latest) < truth - 0.04


def test_experiment_scores_growth_and_does_not_depend_on_workers():
    cell = EpidemicCell(Epidemic(crowd(1500, 70), COURSE, 5), Reports(0.5, DELAY))
    interval = tuple(cell.truth().sum(0) / cell.truth().sum())
    analyses = {"growth": Analysis(DailyGrowth()), "infections": Analysis(EarlyInfections(), InfectionsFit(interval))}
    experiment = Experiment({"town": cell}, analyses, 24, seed=3)
    one, two = experiment.run(), experiment.run(workers=2)
    assert all(np.array_equal(one.estimates[key], two.estimates[key], equal_nan=True) for key in one.estimates)
    growth, infections = one.summary()
    assert growth.truth == pytest.approx(np.exp(0.108), abs=0.001)
    assert infections.truth == pytest.approx(1.71, abs=0.01)
    assert infections.recorded == pytest.approx(infections.truth, rel=0.06)
    assert "until" in str(one.manifest)


@pytest.mark.parametrize("wrong", [{"share": 1.2}, {"share": []}, {"delay": (0.5,)}, {"delay": ()}, {"until": 0}, {"dated": "guess"}])
def test_impossible_reports_are_refused(wrong):
    with pytest.raises(ValueError):
        Reports(**wrong)


def test_share_must_cover_the_days():
    with pytest.raises(ValueError, match="28 days"):
        EpidemicCell(LARGE, Reports(share=np.ones(7))).recorded()


def test_expected_reports_need_contacts_that_stay():
    def expected(**changes):
        return EpidemicCell(replace(LARGE, **changes)).recorded()

    half_risk = expected(course=replace(COURSE, risk=COURSE.risk / 2))
    assert expected(protection=np.full(50_000, 0.5)) == pytest.approx(half_risk, rel=1e-9)
    assert expected(contacts=np.full(DAYS, 0.5)) == pytest.approx(half_risk, rel=1e-3)
    assert np.array_equal(expected(first_cases=np.arange(40)), expected())
    for changed in (replace(LARGE, contacts=np.linspace(0, 1, DAYS)), replace(LARGE, arrivals=np.ones(DAYS))):
        assert EpidemicCell(changed).draw(np.random.default_rng(1)).sum() > 0
        with pytest.raises(ValueError, match="contacts change or people arrive"):
            EpidemicCell(changed).recorded()
