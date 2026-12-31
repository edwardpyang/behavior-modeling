import forecasts
import numpy as np
import pytest
from forecasts import (
    BLOCK,
    GROUP,
    LEFT,
    NAMES,
    PENALTY,
    RIGHT,
    TEST,
    TRAINING,
    WITH_PAIRS,
    WITHOUT_PAIRS,
    WORLDS,
    brier,
    credited,
    fitted_activity,
    gain,
    main,
    return_error,
    run,
)
from scipy.special import logit

REPETITIONS = 12


@pytest.fixture(scope="module")
def results():
    return run(REPETITIONS)


def made_up(seed=1):
    """Return contacts by day and pair, with rates that differ between pairs."""
    generator = np.random.default_rng(seed)
    return np.less(generator.random((TRAINING + TEST, len(LEFT))), generator.beta(0.5, 4, (1, len(LEFT))))


def predict(met):
    return forecasts.forecasts(met, np.full(len(LEFT), 0.1), 0.0)


def place(one, other):
    return int(np.flatnonzero((one == LEFT) & (other == RIGHT))[0])


@pytest.mark.parametrize("world", WORLDS)
def test_pairs_are_credited_only_where_they_tell_more(results, world):
    scores = results[world][:, 0]
    assert tuple(pair for pair in WITH_PAIRS if credited(scores, pair)) == WORLDS[world].credited


def test_the_fitted_activity_is_needed(results):
    """Without it, pair history would be credited in a world where no pair has any memory or preference."""
    scores = results["diagnostic"][:, 0]
    assert gain(scores, "pair history", "group rates").better
    assert gain(scores, "pair history", "individual histories").better
    assert not gain(scores, "pair history", "fitted activity").better


def test_no_forecast_beats_the_true_chances(results):
    for scores in results.values():
        average = scores[:, 0].mean(0)
        assert average.argmin() == NAMES.index("true chances") or average.min() == pytest.approx(average[NAMES.index("true chances")], rel=2e-3)


def test_the_return_error_cannot_tell_persistence_from_a_constant(results):
    persistence, constant = (NAMES.index(name) for name in ("persistence", "constant return"))
    for scores in results.values():
        assert scores[:, 1, persistence].mean() == pytest.approx(scores[:, 1, constant].mean(), abs=0.004)


def test_scores_by_hand():
    # Five pairs met yesterday. Four of them meet again.
    chance, met, yesterday = np.full((1, 5), 0.8), np.array([[1, 1, 1, 1, 0]], bool), np.ones((1, 5), bool)
    assert brier(chance, met) == pytest.approx(0.16)
    assert return_error(chance, met, yesterday) == pytest.approx(0)
    assert np.isnan(return_error(chance, met, ~yesterday))
    # Days count equally, whatever their number of prior contacts.
    prior = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], bool)
    assert return_error(np.full((2, 5), 0.5), np.array([[1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], bool), prior) == pytest.approx(0.4)


def test_later_days_do_not_change_earlier_forecasts():
    met = made_up()
    changed = met.copy()
    changed[TRAINING + 3 :] = ~changed[TRAINING + 3 :]
    before, after = predict(met), predict(changed)
    for name in NAMES:
        # The forecast for a day uses the day before, so the first change shows one day later.
        assert np.array_equal(before[name][:4], after[name][:4])


def test_only_pair_forecasts_know_who_met_whom():
    """Swap partners within groups on a training day. Every person keeps the same number of contacts with each group."""
    met = made_up()
    kept, swapped = [place(0, 40), place(1, 41)], [place(0, 41), place(1, 40)]
    assert GROUP[0] == GROUP[1] != GROUP[40] == GROUP[41]
    met[:10, kept], met[:10, swapped] = True, False
    other = met.copy()
    other[:10, kept], other[:10, swapped] = False, True
    before, after = predict(met), predict(other)
    for name in WITHOUT_PAIRS:
        assert after[name] == pytest.approx(before[name], abs=1e-5)
    assert np.abs(after["pair history"] - before["pair history"]).max() > 0.3


def test_fitted_activity_meets_its_conditions():
    """At the best fit, expected and real contacts agree for each pair of groups, and differ by the penalty for each person."""
    contacts = made_up()[:TRAINING].sum(0).astype(float)
    rate = (np.bincount(BLOCK, contacts) / np.bincount(BLOCK) / TRAINING)[BLOCK]
    chance = fitted_activity(contacts, TRAINING, rate)
    rest = contacts - TRAINING * chance
    assert np.bincount(BLOCK, rest) == pytest.approx(0, abs=0.01)
    odds = logit(chance)
    # The effect of a person, from two pairs with a third person of the same group and one pair of those two.
    effect = np.array([odds[place(0, 1)] - odds[place(1, 2)], odds[place(0, 1)] - odds[place(0, 2)]])
    left = np.bincount(LEFT, rest, len(GROUP)) + np.bincount(RIGHT, rest, len(GROUP))
    assert effect == pytest.approx([(left[0] - left[2]) / (2 * PENALTY), (left[1] - left[2]) / (2 * PENALTY)], abs=0.05)


def test_groups_that_never_or_always_meet_stay_there():
    met = made_up()
    met[:, BLOCK == 0], met[:, BLOCK == 1] = False, True
    found = predict(met)
    for name in WITHOUT_PAIRS:
        assert np.all(found[name][:, BLOCK == 0] == 0)
        assert np.all(found[name][:, BLOCK == 1] == 1)


def test_ties_are_not_wins():
    scores = np.tile(np.arange(len(NAMES), dtype=float), (5, 1))
    scores[:, NAMES.index("pair history")] = scores[:, NAMES.index("group rates")]
    assert gain(scores, "pair history", "group rates").tie
    assert not credited(scores, "pair history")


def test_workers_do_not_change_scores():
    for one, two in zip(run(3).values(), run(3, workers=2).values(), strict=True):
        assert np.array_equal(one, two)


def test_main_prints_every_world(capsys):
    main(["--repetitions", "2"])
    printed = capsys.readouterr().out
    assert all(world in printed for world in WORLDS)
