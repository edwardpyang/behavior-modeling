import json

import numpy as np
import pytest
import sharing
from sharing import ALIKE, CONDITIONS, CONTACTS, FULL, LEVELS, SPLIT, Setting, Study, Tune, judge, main, stack, town

from socialsim import ExposureTable
from socialsim.repeat import repeat


@pytest.fixture
def small(monkeypatch):
    """Make everything small enough for a test."""
    for name, value in {"PEOPLE": 1000, "DAYS": 15, "STARTERS": 10, "TUNING": 4, "CAMPAIGNS": 2}.items():
        monkeypatch.setattr(sharing, name, value)


def test_people_meet_as_often_as_said():
    people = town()
    expected = people.network.expected()[0]
    assert 2 * expected.sum() / people.level.size == pytest.approx(CONTACTS, rel=0.01)
    # Nine of ten contacts stay within a circle, and both circles have the same mix of activity.
    assert expected.trace() / expected.sum() == pytest.approx(0.9, abs=0.002)
    assert np.ptp(np.bincount(people.circle * len(LEVELS) + people.level)) == 0


def test_willingness_averages_one():
    people = town()
    found = {name: condition.willingness(people, np.random.default_rng(1)) for name, condition in CONDITIONS.items()}
    uneven = {name: values for name, values in found.items() if values is not None}
    assert list(uneven) == ["willingness varies", "active people are more willing", "one circle is more willing"]
    for values in uneven.values():
        assert values.mean() == pytest.approx(1, abs=0.03)
    active, circle = uneven["active people are more willing"], uneven["one circle is more willing"]
    assert active[people.level == 4][0] / active[people.level == 2][0] == pytest.approx(2)
    assert [circle[people.circle == number][0] for number in (0, 1)] == [0.5, 1.5]


def test_tuning_reaches_the_wanted_number(small):
    setting = Setting("half of contacts are not noticed", "one is enough", 200)
    first = Tune((setting,))(0)
    reached = [run[0].reached for run in repeat(Study((setting,), (first,), seed=5), 20)]
    assert np.mean(reached) == pytest.approx(200, rel=0.25)


def test_results_do_not_depend_on_the_other_settings(small):
    one, other = Setting("willingness varies", "need several", 100), Setting("ads that are not recorded", "lose interest", 100)
    both = Study((one, other), (0.05, 0.1))(3)
    assert Study((other,), (0.1,))(3) == both[1:]
    assert set(both[0].fits) == {"one campaign", ALIKE, SPLIT, FULL}


def test_tables_of_campaigns_keep_levels_of_their_own():
    one = ExposureTable(np.array([[9, 4, 1]]), np.array([[2, 1, 0]]))
    other = ExposureTable(np.array([[7], [5]]), np.array([[3], [0]]))
    found = stack([one, other])
    assert found.exposed.tolist() == [[9, 4, 1], [7, 0, 0], [5, 0, 0]]
    assert found.took.tolist() == [[2, 1, 0], [3, 0, 0], [0, 0, 0]]


def test_verdicts_by_hand():
    fits = np.array([[-1.0, 0.1], [0.5, 0.1], [0.1, 0.1], [0.3, 0.2], [np.nan, np.nan]])
    found = judge(fits, 0.5)
    assert found.says == {"lose interest": 0.2, "need several": 0.2, "cannot tell": 0.4}
    assert found.failed == pytest.approx(0.2)
    assert found.covers == pytest.approx(0.4)
    assert found.average == pytest.approx(-0.025)


def test_command_line(small, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sharing, "CONDITIONS", {name: CONDITIONS[name] for name in ("as the fit assumes", "willingness varies")})
    monkeypatch.setattr(sharing, "sizes", lambda: (Setting("as the fit assumes", "one is enough", 50),))
    monkeypatch.setattr(sharing, "STEPS", 5)
    main(["--repetitions", "3", "--workers", "1", "--save", str(tmp_path / "found.json")])
    shown = capsys.readouterr().out
    assert shown.count("willingness varies") == 9
    assert len(json.loads((tmp_path / "found.json").read_text())["conditions"]["results"]) == 6
