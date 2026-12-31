import json
from dataclasses import replace

import numpy as np
import pytest
import spread
from spread import (
    COURSE,
    FRIEND_CHANCE,
    PEOPLE,
    crowd,
    how_long,
    isolating,
    lasting_pairs,
    main,
    repeating,
    report_cells,
    report_experiments,
    same_growth,
    simulate,
)

from socialsim import Epidemic, days_to_reach
from socialsim.growth import early_growth
from socialsim.rng import stream


@pytest.fixture(scope="module")
def pairs():
    return repeating()


def test_lasting_pairs_keep_expected_contacts():
    network = lasting_pairs(300, 10, 15, FRIEND_CHANCE, np.random.default_rng(1))
    chance = network.probability
    known = chance == FRIEND_CHANCE
    assert known.sum(1).mean() == pytest.approx(15, abs=0.7)
    assert chance.sum(1).mean() == pytest.approx(10, abs=0.4)
    assert np.all(chance.diagonal() == 0)
    with pytest.raises(ValueError, match="friends"):
        lasting_pairs(300, 5, 15, FRIEND_CHANCE, np.random.default_rng(1))


def test_comparisons_hold_equal_what_their_names_say(pairs):
    for contacts in (10, 4):
        base = pairs[f"{contacts} a day, equal risk, new contacts"]
        rate = early_growth(base.early())
        for name, epidemic in pairs.items():
            if not name.startswith(f"{contacts} a day"):
                continue
            met = epidemic.network.probability.sum(1).mean() if len(epidemic.network.groups) > 1 else contacts
            assert met == pytest.approx(contacts, rel=0.05)
            if "equal risk" in name:
                assert epidemic.course == base.course
            else:
                assert early_growth(epidemic.early()) == pytest.approx(rate, abs=1e-4)


def test_meeting_the_same_people_lowers_infections_per_case(pairs):
    for contacts in (10, 4):
        kinds = ("new contacts", "repeat yesterday", "the same people daily")
        new, repeated, daily = (pairs[f"{contacts} a day, equal risk, {kind}"].early().sum() for kind in kinds)
        assert new > repeated > daily
    drop = [
        pairs[f"{contacts} a day, equal risk, {kind}"].early().sum() for contacts in (10, 4) for kind in ("new contacts", "the same people daily")
    ]
    assert drop[2] - drop[3] > 1.5 * (drop[0] - drop[1])


def test_same_growth_finds_the_risk():
    base = Epidemic(crowd(), COURSE)
    changed = same_growth(replace(base, course=replace(COURSE, risk=0.1)), early_growth(base.early()))
    assert changed.course.risk == pytest.approx(COURSE.risk, rel=1e-3)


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
