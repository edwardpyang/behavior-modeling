import json

import numpy as np
import pytest
from covid_contacts import (
    ASYMPTOMATIC,
    DISTINCT_CONTACTS,
    EXPOSURES,
    INFECTED,
    MILD,
    MODERATE,
    OTHER_STUDIES,
    SILENT,
    SILENT_RATIO,
    SILENT_RATIO_INTERVALS,
    SPREAD,
    SPREAD_ODDS,
    elsewhere,
    main,
    margin,
    measure,
    missed,
    observed,
    ratio_to_explain,
    recorded,
    smallest_ratio,
    spread_from_patients,
    study,
    truth,
)
from scipy import stats

from socialsim import standardized


def test_figures_match_the_published_totals_and_percentages():
    assert INFECTED.sum() == 327
    assert EXPOSURES.sum() == 8_999 > DISTINCT_CONTACTS
    for (infected, exposures), percent in ((ASYMPTOMATIC, 1.0), (MILD, 3.7), (MODERATE, 4.5)):
        assert 100 * infected / exposures == pytest.approx(percent, abs=0.05)
    assert SILENT / INFECTED.sum() == pytest.approx(0.187, abs=5e-4)


def test_missed_shares_give_the_published_total_and_ratio():
    for ratio in (0.2, SILENT_RATIO, 0.9):
        silent = missed(ratio)
        assert silent @ INFECTED == pytest.approx(SILENT)
        assert silent[1] / silent[0] == pytest.approx(ratio)
    assert missed(smallest_ratio())[0] == pytest.approx(1)
    with pytest.raises(ValueError, match="more infections without symptoms"):
        missed(SILENT_RATIO_INTERVALS[0][0])


def test_testing_by_symptoms_matches_arithmetic_by_hand():
    silent = missed(SILENT_RATIO)
    found = INFECTED * (1 - silent) / EXPOSURES
    assert recorded(silent) == pytest.approx(found[1] / found[0])
    assert recorded(silent, 1) == pytest.approx((1 - silent[1]) / (1 - silent[0]))
    assert recorded(silent) == pytest.approx(7.8, abs=0.1)
    assert recorded(silent, 1) == pytest.approx(1.95, abs=0.03)


def test_the_ratio_that_explains_a_difference_gives_it_back():
    for spread in (2.2, 3.99):
        assert recorded(missed(ratio_to_explain(spread)), 1) == pytest.approx(spread)


def test_missing_the_same_share_for_all_changes_the_odds_ratio_and_not_the_ratio_of_risks():
    half = np.full(2, 0.5)
    truly = INFECTED[1] / EXPOSURES[1] / (INFECTED[0] / EXPOSURES[0])
    assert recorded(half) == pytest.approx(truly)
    odds = truth().expected()[0]
    odds_ratio = odds[0, 1] * odds[1, 0] / (odds[0, 0] * odds[1, 1])
    assert recorded(half, question=SPREAD_ODDS) != pytest.approx(odds_ratio, rel=0.01)


def test_the_null_world_keeps_the_exposures_and_the_total_infected():
    counts = truth(1).expected()[0]
    assert counts.sum(0) == pytest.approx(EXPOSURES)
    assert counts[0].sum() == pytest.approx(INFECTED.sum())
    assert SPREAD.value(truth(1).expected(), truth(1).groups) == pytest.approx(1)


def test_the_measured_difference_is_significant():
    found = standardized(SPREAD.tables(observed()[None], truth().groups))
    assert found.p < 0.001
    assert found.interval()[0] > 2


def test_other_studies_match_their_published_figures():
    for name, percent in {"Hunan": (1.7, 2.7), "Ningbo": (4.11, 6.30)}.items():
        for (infected, contacts), shown in zip(OTHER_STUDIES[name], percent, strict=True):
            assert 100 * infected / contacts == pytest.approx(shown, abs=0.05)
    (silent, few), (rest, many) = OTHER_STUDIES["Ningbo"]
    assert (silent + rest) / (few + many) == pytest.approx(0.0615, abs=5e-5)


def test_other_studies_found_smaller_ratios():
    found = elsewhere()
    hunan, ningbo = found["Hunan"], found["Ningbo"]
    assert hunan.there.value == pytest.approx(1.60, abs=0.005)
    assert ningbo.there.value == pytest.approx(1.53, abs=0.005)
    assert min(hunan.there.p, ningbo.there.p) > 0.05
    assert hunan.p == pytest.approx(0.024, abs=0.001)
    assert ningbo.p == pytest.approx(0.061, abs=0.001)


def test_a_little_clustering_undoes_the_difference_from_hunan():
    here, (_, p, undone_by) = measure(INFECTED, EXPOSURES), elsewhere()["Hunan"]

    def p_with(times):
        # By hand: the log ratios, and the variance 1/x - 1/n of each log risk.
        counts = np.array([[*INFECTED, 15, 194], [*EXPOSURES, 898, 7_261]])
        gap = np.log([INFECTED[1] / EXPOSURES[1] * EXPOSURES[0] / INFECTED[0], 194 / 7_261 * 898 / 15])
        return 2 * stats.norm.sf((gap[0] - gap[1]) / (times * (1 / counts[0] - 1 / counts[1]).sum() ** 0.5))

    assert p_with(1) == pytest.approx(p)
    assert undone_by == pytest.approx(1.154, abs=0.0005)
    assert p_with(undone_by) == pytest.approx(0.05)
    assert p_with(1.16) == pytest.approx(0.051, abs=0.0005)
    assert elsewhere()["Ningbo"].undone_by < 1
    assert margin(here.point / here.se) > 2


def test_simulated_studies():
    results = study(600, seed=2).run()
    rows = {row.cell: row for row in results.summary()}
    assert rows["everyone tested"].coverage > 0.93
    assert rows["misses the same share for all"].coverage > 0.93
    # The estimate is about twice the truth, yet most intervals reach it: under five infections remain in one group.
    assert rows["tested if symptoms"].bias > np.log(1.9)
    assert 0.7 < rows["tested if symptoms"].coverage < 0.9
    # A significant difference where there is none, far more often than 5%.
    assert rows["no true difference, tested if symptoms"].rejection > 0.4
    assert rows["everyone tested, patients differ (0.25)"].coverage < 0.92
    varied = spread_from_patients(results)
    assert 1 < varied[0.1] < varied[0.25]
    assert varied[0.25] > elsewhere()["Hunan"].undone_by


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    assert len(json.loads(path.read_text())["summary"]) == 6
    assert "as measured: 3.99" in capsys.readouterr().out
