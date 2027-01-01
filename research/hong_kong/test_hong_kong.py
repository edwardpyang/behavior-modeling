from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from hong_kong import (
    COUNTED,
    DAYS,
    GROWTH,
    PEOPLE,
    PERIODS,
    START,
    VERSIONS,
    Contacts,
    Inputs,
    activity,
    delays,
    draw_inputs,
    growth_by_window,
    known,
    main,
    positive_share,
    small_wave,
    spread,
    told_apart,
    verdict,
)
from scipy.optimize import brentq


def made_up_survey(people=4000, differ=0.7, fall=0.6):
    """Ask made-up people on two days of a period each. Their contacts are Poisson around a level of their own."""
    generator = np.random.default_rng(5)
    days, persons, numbers = [], [], []
    for place, (first, last) in enumerate(PERIODS):
        own = 6 * (1 if place == 0 else fall) * generator.gamma(1 / differ**2, differ**2, people)
        for _ in range(2):
            days.append(np.datetime64(first) + generator.integers((last - first).days + 1, size=people).astype("timedelta64[D]"))
            persons.append(np.arange(people) + place * people)
            numbers.append(generator.poisson(own))
    return Contacts(np.concatenate(days), np.concatenate(persons).astype(str), np.concatenate(numbers).astype(float))


CASES = {date(2021, 12, 31) + timedelta(day): 2.6 * np.exp(0.15 * day) for day in range(60)}


@pytest.fixture(scope="module")
def inputs():
    return draw_inputs(made_up_survey(), CASES, np.random.default_rng(1), 200)


def one(**changes):
    """One draw with plain values."""
    plain = {"growth": 0.2, "gap": 3.0, "protected": 0.0, "reported": 0.25, "differ": 0.7, "after": 2.0, "long": 7.0, "found": 0.75}
    return Inputs(cases=40_000, contacts=np.ones((1, DAYS)), **{name: np.array([value]) for name, value in (plain | changes).items()})


def test_what_the_survey_gives_is_what_people_are_like():
    survey, generator = made_up_survey(), np.random.default_rng(2)
    before, later = (survey.between(period).means(generator, 200) for period in PERIODS[:2])
    assert before.mean() == pytest.approx(6, rel=0.04)
    assert later.mean() == pytest.approx(3.6, rel=0.04)
    # Chance on a day adds to the spread of single answers, and must not count.
    early = survey.between(PERIODS[0])
    assert early.number.std() / early.number.mean() > 0.78
    assert early.lasting(generator, 50).mean() == pytest.approx(0.7, abs=0.04)
    # Two answers of a person are not two people, so the average is as uncertain as this says.
    assert before.std() == pytest.approx(6 * (0.7**2 + 1 / 6 / 2) ** 0.5 / 4000**0.5, rel=0.15)


def test_activity_and_delays():
    level = activity(np.array([0.0, 0.5, 1.0]))
    assert level.mean(1) == pytest.approx(1)
    assert level[0] == pytest.approx(1, abs=0.01)
    assert level.std(1)[1:] == pytest.approx([0.5, 1.0], rel=0.12)
    chance = delays(np.array([2.3, 3.5]))
    assert chance.sum(1) == pytest.approx(1)
    assert chance @ np.arange(1, chance.shape[1] + 1) == pytest.approx([2.3, 3.5], rel=0.06)


@pytest.mark.parametrize("differ", [0.0, 0.7])
@pytest.mark.parametrize("protected", [0.0, 0.2])
def test_the_share_infected_solves_the_final_size_equation(differ, protected):
    level, force = activity(np.array([differ])), 2.2
    found = spread(np.array([force]), np.array([1e-9]), one(protected=protected), np.ones((1, 600)), level, 600).mean() * 600
    weight = level[0] / (level[0] ** 2).mean()

    def left_over(pressure):
        # Each level is infected with this chance, and passes on in proportion to its activity.
        return (level[0] * (1 - np.exp(-force * weight * pressure))).mean() - pressure

    pressure = brentq(left_over, 1e-6, 1)
    assert found == pytest.approx((1 - protected) * (1 - np.exp(-force * weight * pressure)).mean(), rel=1e-4)


@pytest.mark.parametrize("uneven", [False, True])
@pytest.mark.parametrize("changing", [False, True])
def test_waves_start_as_they_should(inputs, uneven, changing):
    infected = small_wave(inputs, uneven, changing).infected
    first, last = ((day - START).days for day in GROWTH)
    rate = np.log(infected[:, last] / infected[:, first]) / (last - first)
    assert rate == pytest.approx(inputs.growth, abs=1e-4)
    share = inputs.cases / PEOPLE / inputs.reported
    assert infected[:, : (COUNTED - START).days + 1].sum(1) == pytest.approx(share, rel=0.15)


def test_early_growth_follows_from_the_delays():
    draw, level = one(), np.ones((1, 1))
    new = spread(np.array([1.8]), np.ones(1), draw, draw.contacts, level, 120, depletes=False)[0, :, 0]
    rate = np.log(new[119] / new[109]) / 10
    chance = delays(draw.gap)[0]
    assert 1.8 * (chance * np.exp(-rate * np.arange(1, len(chance) + 1))).sum() == pytest.approx(1, abs=1e-6)


def test_contacts_act_from_their_day_on():
    nobody = np.ones((1, DAYS))
    nobody[:, 60:] = 0
    wave = small_wave(replace(one(), contacts=nobody), True, True).infected
    assert wave[0, 59] > 0
    assert not wave[0, 60:].any()
    assert small_wave(replace(one(), contacts=nobody), True, False).infected[0, 60] > 0


def test_positive_share_by_hand():
    steady = np.full((1, 40), 0.01)
    assert positive_share(steady, one())[0, 30] == pytest.approx(0.01 * 7 * 0.75)
    single = np.zeros((1, 40))
    single[0, 10] = 1
    # Positive from day 2 to day 9 after infection, where a day runs from half a day before to half a day after it.
    assert positive_share(single, one())[0, 11:21] == pytest.approx(0.75 * np.array([0, 0.5, 1, 1, 1, 1, 1, 1, 0.5, 0]))


def test_known_inputs_do_not_vary(inputs):
    better = known(inputs, "growth", "contacts")
    assert np.ptp(better.growth) == 0
    assert np.ptp(better.contacts, 0).max() == 0
    assert np.array_equal(better.gap, inputs.gap)
    wide, narrow = (np.ptp(small_wave(row, True, True).infected.sum(1)) for row in (inputs, better))
    assert narrow < wide


def test_growth_by_window():
    assert list(growth_by_window(CASES).values()) == pytest.approx([0.15] * 3)


def test_the_rules():
    assert verdict(np.linspace(0, 1, 1001), (0.97, 1.2)) == (pytest.approx(0.025), pytest.approx(0.975), True)
    assert not verdict(np.linspace(0, 1, 1001), (0.98, 1.2))[2]
    assert not verdict(np.linspace(0, 1, 1001), (-1, 0.02))[2]


def test_the_rules_seldom_reject_a_true_version_and_can_reject_a_wrong_one(inputs):
    waves = [small_wave(inputs, False, False), small_wave(known(inputs, "growth", "gap"), True, True)]
    rejected = told_apart(waves, np.random.default_rng(3))
    assert np.all(rejected.diagonal() < 0.15)
    assert rejected[1, 0] > 0.3


def test_rows_are_the_truth_and_columns_the_version_that_is_judged(inputs):
    # The second has the same middle as the first and hardly varies. So it is often wrong about the first, and not the reverse.
    vague, sharp = (small_wave(row, True, True) for row in (inputs, known(inputs, "growth", "gap", "differ", "protected", "contacts")))
    rejected = told_apart([vague, sharp], np.random.default_rng(4))
    assert rejected[0, 1] > rejected[1, 0] + 0.3


def test_report(tmp_path, capsys):
    survey = made_up_survey(300)
    rows = "\n".join(f"{person},{day},{number}" for person, day, number in zip(survey.person, survey.day, survey.number, strict=True))
    (tmp_path / "contacts.csv").write_text("part_id_unique,date,contact_number\n" + rows)
    (tmp_path / "cases.csv").write_text("Date,numcases\n" + "\n".join(f"{day},{number}" for day, number in CASES.items()))
    main([str(tmp_path), "--draws", "60"])
    printed = capsys.readouterr().out
    for name in (*VERSIONS, "growth, gap", "Lasting difference"):
        assert name in printed
