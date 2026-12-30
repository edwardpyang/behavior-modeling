import json

import numpy as np
import pytest
from covid_contacts import (
    ASYMPTOMATIC,
    CONTACTS,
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
    missed,
    observed,
    ratio_to_explain,
    recorded,
    smallest_ratio,
    study,
    truth,
)

from socialsim import standardized


def test_figures_match_the_published_totals_and_percentages():
    assert INFECTED.sum() == 327
    assert CONTACTS.sum() == 8_999
    for (infected, contacts), percent in ((ASYMPTOMATIC, 1.0), (MILD, 3.7), (MODERATE, 4.5)):
        assert 100 * infected / contacts == pytest.approx(percent, abs=0.05)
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
    found = INFECTED * (1 - silent) / CONTACTS
    assert recorded(silent) == pytest.approx(found[1] / found[0])
    assert recorded(silent, 1) == pytest.approx((1 - silent[1]) / (1 - silent[0]))
    assert recorded(silent) == pytest.approx(7.8, abs=0.1)
    assert recorded(silent, 1) == pytest.approx(1.95, abs=0.03)


def test_the_ratio_that_explains_a_difference_gives_it_back():
    for spread in (2.2, 3.99):
        assert recorded(missed(ratio_to_explain(spread)), 1) == pytest.approx(spread)


def test_missing_the_same_share_for_all_changes_the_odds_ratio_and_not_the_ratio_of_risks():
    half = np.full(2, 0.5)
    truly = INFECTED[1] / CONTACTS[1] / (INFECTED[0] / CONTACTS[0])
    assert recorded(half) == pytest.approx(truly)
    odds = truth().expected()[0]
    odds_ratio = odds[0, 1] * odds[1, 0] / (odds[0, 0] * odds[1, 1])
    assert recorded(half, question=SPREAD_ODDS) != pytest.approx(odds_ratio, rel=0.01)


def test_the_null_world_keeps_the_contacts_and_the_total_infected():
    counts = truth(1).expected()[0]
    assert counts.sum(0) == pytest.approx(CONTACTS)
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
    assert hunan[0].value == pytest.approx(1.60, abs=0.005)
    assert ningbo[0].value == pytest.approx(1.53, abs=0.005)
    assert min(hunan[0].p, ningbo[0].p) > 0.05
    assert hunan[1] == pytest.approx(0.024, abs=0.001)
    assert ningbo[1] == pytest.approx(0.061, abs=0.001)


def test_simulated_studies():
    rows = {row.cell: row for row in study(600, seed=2).run().summary()}
    assert rows["everyone tested"].coverage > 0.93
    assert rows["misses the same share for all"].coverage > 0.93
    # The estimate is about twice the truth, yet most intervals reach it: under five infections remain in one group.
    assert rows["tested if symptoms"].bias > np.log(1.9)
    assert 0.7 < rows["tested if symptoms"].coverage < 0.9
    # A significant difference where there is none, far more often than 5%.
    assert rows["no true difference, tested if symptoms"].rejection > 0.4
    assert rows["everyone tested, patients differ (0.25)"].coverage < 0.92


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    assert len(json.loads(path.read_text())["summary"]) == 6
    assert "as measured: 3.99" in capsys.readouterr().out
