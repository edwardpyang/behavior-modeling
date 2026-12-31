import json
from dataclasses import replace

import numpy as np
import pytest
import spread
from spread import (
    COURSE,
    DELAY,
    PEOPLE,
    average_where,
    crowd,
    equal_friends,
    how_long,
    isolating,
    lasting_pairs,
    main,
    per_case,
    random_friends,
    repeating,
    report_cells,
    report_experiments,
    simulate,
    with_risk,
)

from socialsim import Epidemic, EpidemicCell, InfectionsFit, days_to_reach
from socialsim.growth import early_growth
from socialsim.rng import stream


@pytest.fixture(scope="module")
def pairs():
    return repeating(sets=1)


def test_equal_friends_are_equal_and_otherwise_random():
    one, other = (equal_friends(200, 6, np.random.default_rng(seed)) for seed in (1, 2))
    for known in (one, other):
        assert np.all(known.sum(1) == 6)
        assert np.array_equal(known, known.T)
        assert not known.diagonal().any()
        # Friends of friends are friends no more often than by chance: about 6 * 5 / 2 * 5 / 199 triangles each.
        links = known.astype(int)
        assert np.trace(links @ links @ links) / 200 / 2 < 1.2
    assert (one & other).sum() / 200 < 1
    for friends in (5, 0, 200):
        with pytest.raises(ValueError, match="friends"):
            equal_friends(200, friends, np.random.default_rng(1))


def test_random_friends_are_uneven():
    for seed in range(3):
        known = random_friends(2000, 4, np.random.default_rng(seed))
        assert np.array_equal(known, known.T)
        assert not known.diagonal().any()
        count = known.sum(1)
        # Exactly four on average, so that only the spread between people differs from equal friends.
        assert count.mean() == 4
        assert count.var() == pytest.approx(4, rel=0.15)


def test_lasting_pairs_keep_expected_contacts():
    known = equal_friends(300, 6, np.random.default_rng(1))
    network = lasting_pairs(known, 4, 0.5)
    assert network.probability.sum(1) == pytest.approx(4)
    assert np.all(network.probability[known] == 0.5)
    with pytest.raises(ValueError, match="friends"):
        lasting_pairs(known, 2, 0.5)


def test_comparisons_hold_equal_what_their_names_say(pairs):
    for contacts in (10, 4):
        (base,) = pairs[f"{contacts} a day, equal risk, new contacts"]
        rate = early_growth(base.early())
        for name, versions in pairs.items():
            if not name.startswith(f"{contacts} a day"):
                continue
            for epidemic in versions:
                met = epidemic.network.probability.sum(1) if len(epidemic.network.groups) > 1 else np.array([contacts])
                assert met.mean() == pytest.approx(contacts)
                if "daily" in name:
                    # Nobody meets anyone but friends.
                    assert set(np.unique(epidemic.network.probability)) == {0, 1}
                # Only the setting that says so gives some people more contacts than others.
                assert (met.std() > 0.5) == ("uneven" in name)
                if "equal risk" in name:
                    assert epidemic.course == base.course
                else:
                    assert early_growth(epidemic.early()) == pytest.approx(rate, abs=1e-4)


def test_meeting_the_same_people_lowers_infections_per_case(pairs):
    def infects(contacts, kind):
        return pairs[f"{contacts} a day, equal risk, {kind}"][0].early().sum()

    for contacts in (10, 4):
        kinds = ("new contacts", "repeat yesterday", "regulars on half of days", "the same people daily")
        values = [infects(contacts, kind) for kind in kinds]
        assert values == sorted(values, reverse=True)
        # Uneven numbers of friends hide part of the loss.
        assert infects(contacts, "the same daily, uneven") > infects(contacts, "the same people daily") + 0.1
    assert infects(4, "the same people daily") < infects(10, "the same people daily") - 0.2


def test_with_risk_finds_the_risk():
    base = Epidemic(crowd(), COURSE)
    start = replace(base, course=replace(COURSE, risk=0.1))
    for goal in (early_growth, per_case):
        assert with_risk(start, goal, goal(base.early())).course.risk == pytest.approx(COURSE.risk, rel=1e-3)


def test_peaks_are_compared_at_equal_infections_per_case():
    cells = how_long()
    for peak in ("-3", "+0"):
        assert cells[f"10 first, peak {peak}, equal infections per case"].early().sum() == pytest.approx(cells["10 first"].early().sum(), abs=1e-3)
        assert cells[f"10 first, peak {peak}, equal risk"].course.risk == COURSE.risk


def test_isolation_moves_infections_before_symptoms():
    cells = isolating()

    def before(name):
        early = cells[name].early()
        return early[0].sum() / early.sum()

    assert before("nobody") < before("90% from day 3") < before("90% from day 1") < before("90% from day 0")
    assert cells["90% from day 0"].early().sum() < 0.75 * cells["nobody"].early().sum()


def test_summary_of_epidemics_by_hand():
    epidemic = Epidemic(crowd(200, days=120), COURSE)
    found = simulate(epidemic, "test", 40, 5)
    days = [days_to_reach(epidemic.draw(stream(5, number, "epidemic", "test")), 0.1) for number in range(40)]
    assert found.never[0] == np.isnan(days).mean() > 0
    assert found.days[0] == pytest.approx(np.nanpercentile(days, [50, 2.5, 97.5]))
    assert found.doubling == pytest.approx(np.log(2) / found.rate)
    assert simulate(epidemic, "test", 40, 5, workers=2) == found


def test_average_where_by_hand():
    values, counted = np.array([1.0, 3.0, 5.0, 9.0]), np.array([True, True, True, False])
    unit = np.array([0, 0, 1, 2])
    average, error = average_where(values, counted, unit)
    assert average == 3
    # Units miss the average by 4 - 6, 5 - 3 and 0 in total, over 3 values that count.
    assert error == pytest.approx(np.std([-2, 2, 0], ddof=1) * 3**0.5 / 3)
    assert average_where(values, np.ones(4, bool), np.arange(4)) == pytest.approx((4.5, values.std(ddof=1) / 2))
    assert np.isnan(average_where(values, np.zeros(4, bool), unit)).all()


def test_error_covers_sets_that_succeed_at_different_rates():
    generator, found = np.random.default_rng(1), []
    unit = np.arange(600) % 30
    for _ in range(1500):
        rate, level = generator.uniform(0, 0.9, 30), generator.normal(0.5, 0.1, 30)
        found.append(average_where(level[unit] + generator.normal(0, 0.05, 600), np.less(generator.random(600), rate[unit]), unit))
    averages, errors = np.array(found).T
    assert errors.mean() == pytest.approx(averages.std(), rel=0.08)


def test_reports_are_late_by_three_days_on_average():
    assert np.dot(DELAY, range(len(DELAY))) == pytest.approx(3, abs=0.05)


def test_the_doubled_interval_is_twice_as_long():
    analyses, means = report_experiments(PEOPLE, 2, 1)[0].analyses, []
    for name in ("right interval", "interval twice as long"):
        fit = analyses[f"infections, {name}"].estimator
        assert isinstance(fit, InfectionsFit)
        assert sum(fit.interval) == pytest.approx(1)
        means.append(np.dot(fit.interval, np.arange(1, len(fit.interval) + 1)))
    assert means[1] == pytest.approx(2 * means[0])


def test_reports_see_the_same_outbreaks():
    early, latest = report_experiments(PEOPLE, 2, 1)
    seen = []
    for experiment in (early, latest):
        assert experiment.common_random_numbers
        for cell in experiment.cells.values():
            assert isinstance(cell, EpidemicCell)
            seen.append(cell.epidemic.draw(stream(1, 0, "draw", "")).infected)
    assert all(np.array_equal(seen[0], other) for other in seen)


def test_sets_of_friendships_are_taken_in_turn():
    small, large = (Epidemic(crowd(100, contacts, days=100), COURSE, 5) for contacts in (3.0, 40.0))
    found = simulate([small, large], "test", 40, 5)

    def reached(version, number):
        return (version.draw(stream(5, number, "epidemic", "test")).infected >= 0).mean()

    expected = [np.mean([reached(version, number) for number in range(start, 40, 2)]) for start, version in enumerate((small, large))]
    assert found.infected_all == pytest.approx(np.mean(expected))
    assert found.sets[0] == [small.early().sum(), large.early().sum()]
    assert found.sets[1][1] == pytest.approx(expected[1])
    assert found.infected > found.infected_all
    # Outbreaks among the same friends are one unit in the simulation error, which has only two units here.
    size = np.array([reached((small, large)[number % 2], number) for number in range(40)])
    assert 0 < (size >= 0.1).sum() < 40
    assert (found.infected, found.infected_mcse) == pytest.approx(average_where(size, size >= 0.1, np.arange(40) % 2))


def test_more_first_cases_are_faster_and_fail_less():
    cells = how_long()
    one, ten = (simulate(replace(cells[name], network=crowd(500)), name, 60, 1) for name in ("1 first", "10 first"))
    assert one.never[0] > 0.1 > ten.never[0]
    assert one.days[0][0] > ten.days[0][0]


def test_reports_are_named_after_what_they_do():
    cells = report_cells(PEOPLE)
    assert len(cells) == 5
    assert all((cell.reports.until is not None) == name.startswith("last") for name, cell in cells.items())
    first, latest = report_experiments(PEOPLE, 2, 1)
    assert set(first.cells) | set(latest.cells) == set(cells)
    rows = {(row.cell.rsplit(",", 1)[0].rsplit(", 2", 1)[0], row.analysis): row for row in first.run().summary()}
    right = rows["30% of cases, late", "infections, right interval"]
    assert right.recorded == pytest.approx(right.truth, rel=0.01)
    assert rows["30% of cases, late", "infections, interval twice as long"].recorded > 1.3 * right.truth


def test_study_runs(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(spread, "how_long", lambda: {"1 first": Epidemic(crowd(300, days=80), COURSE)})
    monkeypatch.setattr(spread, "repeating", dict)
    monkeypatch.setattr(spread, "isolating", dict)
    monkeypatch.setattr(spread, "report_cells", lambda people: report_cells(1000, 70))
    main(["--repetitions", "3", "--output", str(tmp_path / "out.json")])
    printed = capsys.readouterr().out
    assert "MADE UP" in printed
    assert "days to 10%" in printed
    assert len(json.loads((tmp_path / "out.json").read_text())) == 7
