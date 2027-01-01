from itertools import product

import numpy as np
import pytest
from exit_wave import SECOND, THIRD, Limits, Survey, infected_answers, least_difference, main, true_share


def answers(generator, share, answering, tested, noticed, elsewhere, people=2_000_000, chance=0.05):
    """Ask people one by one, without using any formula of the study."""
    infected = generator.random(people) < share
    answered = generator.random(people) < np.where(infected, chance * answering, chance)
    positive = infected & (generator.random(people) < tested)
    symptoms = ~positive & (generator.random(people) < np.where(infected, noticed, elsewhere))
    return Survey("simulated", positive[answered].mean(), symptoms[answered].mean())


@pytest.mark.parametrize("survey", [SECOND, THIRD, Survey("few", 0.05, 0.02), Survey("nobody", 0.0, 0.0)])
@pytest.mark.parametrize("limits", [Limits(), Limits(noticed=0.9, elsewhere=0.1), Limits(noticed=1, elsewhere=0)])
def test_corners_hold_the_extremes(survey, limits):
    found = []
    for noticed, elsewhere in product(np.linspace(limits.noticed, 1, 201), np.linspace(0, limits.elsewhere, 201)):
        share = (survey.symptoms + survey.positive * noticed - elsewhere) / (noticed - elsewhere)
        if survey.positive - 1e-12 <= share <= 1 + 1e-12:
            found.append(share)
    assert infected_answers(survey, limits) == pytest.approx((min(found), max(found)), abs=0.01)


def test_symptoms_that_mean_an_infection_leave_nothing_open():
    low, high = infected_answers(THIRD, Limits(noticed=1, elsewhere=0))
    assert low == high == pytest.approx(102_645 / 138_073)


def test_impossible_input_is_refused():
    with pytest.raises(ValueError, match="shares of the same people"):
        Survey("too many", 0.7, 0.4)
    for wrong in ({"answering": 0.5}, {"noticed": 0.2}, {"elsewhere": 0.8}):
        with pytest.raises(ValueError, match="at least 1"):
            Limits(**wrong)


def test_simulated_surveys_within_the_limits_are_never_ruled_out():
    generator, limits = np.random.default_rng(1), Limits()
    for _ in range(40):
        early = generator.uniform(0.3, 0.95)
        truth = early, generator.uniform(early, 0.97)
        surveys = []
        for share in truth:
            answering, tested = 2 ** generator.uniform(-0.95, 0.95), generator.uniform(0.3, 0.9)
            surveys.append(answers(generator, share, answering, tested, generator.uniform(0.72, 1), generator.uniform(0, 0.28)))
        low, high = true_share(surveys, limits)
        assert low <= truth[1] <= high
        alone = true_share(surveys[1:], limits)
        assert alone[0] <= low + 1e-12
        assert high == pytest.approx(alone[1])


def test_surveys_beyond_the_limits_can_miss_the_truth():
    # Infected people are six times as likely to answer, and the limit says two.
    low, _ = true_share([answers(np.random.default_rng(2), 0.4, 6, 0.8, 1, 0)], Limits())
    assert low > 0.4


def test_equal_truth_and_different_answers_need_the_difference_between_them():
    plain, generator = Limits(noticed=1, elsewhere=0), np.random.default_rng(3)
    surveys = [answers(generator, 0.8, times, 0.7, 1, 0) for times in (3, 0.5)]
    # 3 against 0.5 is six times, and the least that explains it is the square root on each side.
    assert least_difference(surveys, plain) == pytest.approx(6**0.5, rel=0.03)
    assert least_difference(surveys[::-1], plain) == 1
    low, high = true_share(surveys, Limits(6**0.5 * 1.03, 1, 0))
    assert high - low < 0.02


def test_published_surveys():
    assert THIRD.positive < SECOND.positive
    assert least_difference((SECOND, THIRD), Limits()) == pytest.approx(1.28, abs=0.01)
    assert np.isnan(true_share((SECOND, THIRD), Limits(1.25))).all()
    assert true_share((SECOND, THIRD), Limits()) == pytest.approx((0.784, 0.899), abs=0.002)
    assert true_share((THIRD,), Limits()) == pytest.approx((0.464, 0.899), abs=0.002)


def test_report(capsys):
    main()
    printed = capsys.readouterr().out
    assert "MADE UP" in printed
    assert "nothing fits" in printed
    assert "78% to 90%" in printed
