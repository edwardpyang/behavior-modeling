from itertools import product

import numpy as np
import pytest
from benchmark import DAYS, FOCAL, HISTORIES, MEMBERS, history_chances, main, reasons, same_choice, same_records, simulate
from scipy import stats

from socialsim.network_metrics import SameGroupShare
from socialsim.rng import stream

EXACT = {
    "pairs repeat": (0.5, 0.82, 0.82, 0.25),
    "pairs differ": (0.5, 0.82, 0.73 / 0.82, 0.25),
    "people prefer a group": (0.5, 0.82, 0.73 / 0.82, 0.41),
}


def test_different_contacts_can_leave_the_same_records():
    less, unrecorded = same_records().values()
    assert less.recorded() == pytest.approx(unrecorded.recorded())
    share = SameGroupShare()
    assert share.value(less.truth(), less.groups) == pytest.approx(0.25)
    assert share.value(unrecorded.truth(), unrecorded.groups) == pytest.approx(0.4)


@pytest.mark.parametrize("name", ["A meets less", "A is recorded less"])
def test_the_whole_distribution_of_records_is_the_same(name):
    """Compare all 64 sets of records of three pairs over two days with chances of 0.2, 0.3 and 0.3."""
    cell, number = same_records()[name], 8000
    found = np.zeros((number, 2, 3), int)
    pairs = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
    for repetition in range(number):
        edges = cell.draw_edges(stream(1, repetition, "contacts", name)).recorded
        for day, left, right in zip(edges.day, edges.left, edges.right, strict=True):
            found[repetition, day, pairs[int(left), int(right)]] = 1
    counts = np.bincount(found.reshape(number, 6) @ 2 ** np.arange(6)[::-1], minlength=64)
    chance = np.array(
        [np.prod([part if met else 1 - part for met, part in zip(case, [0.2, 0.3, 0.3] * 2, strict=True)]) for case in product((0, 1), repeat=6)]
    )
    assert stats.chisquare(counts, number * chance).pvalue > 1e-4


def test_histories_by_transitions():
    # Multiply out the states instead of listing histories.
    for chance, persistence in ((0.5, 0.64), (0.1, 0), (0.9, 0.3)):
        start = np.array([1 - chance, chance])
        step = np.full((2, 2), (1 - persistence)) * start + persistence * np.eye(2)
        found = history_chances(chance, persistence)
        assert found == pytest.approx([start[one] * step[one, two] * step[two, three] for one, two, three in HISTORIES.astype(int)])
        assert found.sum() == pytest.approx(1)


def test_two_days_look_the_same_and_three_do_not():
    repeat = history_chances(0.5, 0.64)
    differ = (history_chances(0.1, 0) + history_chances(0.9, 0)) / 2

    def two_days(histories):
        return histories.reshape(2, 2, 2).sum(2)

    assert two_days(repeat) == pytest.approx(two_days(differ))
    assert two_days(repeat) == pytest.approx(np.array([[0.41, 0.09], [0.09, 0.41]]))
    assert abs(repeat - differ).max() > 0.02


@pytest.mark.parametrize("name", list(reasons()))
def test_simulated_histories_match_the_exact_ones(name):
    reason, exact = reasons()[name]
    if name in EXACT:
        assert exact == pytest.approx(EXACT[name])
    found = simulate(reason, 300, name, seed=2)
    assert np.all(np.abs(np.subtract(found.chances, exact)) < 5 * np.array(found.mcse))
    assert max(found.mcse) < 0.004
    assert found.out_of[0] == 300 * DAYS * FOCAL * 2 * MEMBERS


def test_preferences_can_exist_beside_persistence():
    exact = reasons()["both of the last kind and repeating"][1]
    assert exact.after_one == pytest.approx(0.64 + 0.36 * 0.82)
    assert exact.after_two > exact.after_one
    assert exact.both == pytest.approx(0.41)


@pytest.mark.parametrize(("habit", "expected"), [(0.0, 0.5), (0.8, 0.82)])
def test_habits_repeat_a_group_without_a_second_person(habit, expected):
    share, people = same_choice(habit, 30_000)
    assert people > 25_000
    assert share == pytest.approx(expected, abs=5 * (expected * (1 - expected) / people) ** 0.5)


def test_histories_that_never_happen_have_no_share():
    class Never:
        def draw(self, generator):
            return np.zeros((DAYS, FOCAL, 2 * MEMBERS), bool)

    found = simulate(Never(), 2, "never")
    assert np.isnan(found.chances.after_one)
    assert found.out_of[1] == 0
    assert found.chances.contact == 0


def test_command_line_output(capsys):
    main(["--repetitions", "20"])
    shown = capsys.readouterr().out
    assert "recorded 25.0%" in shown
    assert "exactly 89.02%" in shown
