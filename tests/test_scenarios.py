from functools import partial

import numpy as np
import pytest

from socialsim import Course, Epidemic, Network, days_to_reach, rng, run_outbreaks, share_infected
from socialsim.repeat import repeat

PEOPLE, DAYS = 200, 60
TOWN = Network(("all",), np.zeros(PEOPLE, int), np.broadcast_to(np.ones((1, 1), bool), (DAYS, PEOPLE)), np.array([[0.05]]))
COURSE = Course(incubation_mean=5.8, incubation_shape=3.7, peak=-1, sd=2.2, risk=0.05)
NOTHING = Epidemic(TOWN, COURSE, 2)
IMMUNE = Epidemic(TOWN, COURSE, 2, protection=np.arange(PEOPLE) % 2)
FEWER = Epidemic(TOWN, COURSE, 2, contacts=np.linspace(1, 0, DAYS))
CHOICES = {"nothing": NOTHING, "half are immune": IMMUNE, "fewer contacts": FEWER}


def test_each_result_is_that_of_one_named_outbreak():
    found = run_outbreaks(CHOICES, repetitions=5, seed=3)
    assert list(found) == list(CHOICES)
    for name, epidemic in CHOICES.items():
        by_hand = [(epidemic.draw(rng.stream(3, number, "draw", name)).infected >= 0).mean() for number in range(5)]
        assert found[name].tolist() == by_hand


def test_workers_and_other_choices_change_nothing():
    both = run_outbreaks(CHOICES, repetitions=30)
    spread = run_outbreaks(CHOICES, repetitions=30, workers=2)
    alone = run_outbreaks({"fewer contacts": FEWER}, repetitions=30, workers=2)
    for name in CHOICES:
        assert np.array_equal(both[name], spread[name])
    assert np.array_equal(alone["fewer contacts"], both["fewer contacts"])
    assert both["nothing"].mean() > both["half are immune"].mean()


def test_outbreaks_without_an_answer_are_kept():
    found = run_outbreaks({"immune": IMMUNE}, partial(days_to_reach, share=0.9), 4, workers=2)["immune"]
    assert np.isnan(found).tolist() == [True] * 4


def test_share_infected_counts_first_cases():
    alone = Epidemic(TOWN, Course(incubation_mean=5.8, incubation_shape=3.7, peak=-1, sd=2.2, risk=0), 10)
    assert share_infected(alone.draw(np.random.default_rng(1))) == 10 / PEOPLE


@pytest.mark.parametrize("workers", [1, 2, 3])
@pytest.mark.parametrize("repetitions", [0, 1, 50])
def test_work_comes_back_in_order(workers, repetitions):
    assert repeat(abs, repetitions, workers) == list(range(repetitions))
