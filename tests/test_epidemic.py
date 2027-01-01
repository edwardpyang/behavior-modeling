import pickle
import tracemalloc
from dataclasses import replace
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy import stats

from socialsim import Course, Epidemic, EpidemicDraw, Network, days_to_reach, rng
from socialsim import epidemic as module
from socialsim.epidemic import NEVER, first_infection, growth_rate, hazard
from socialsim.growth import early_growth

COURSE = Course(incubation_mean=5.8, incubation_shape=3.7, peak=-1, sd=2.2, risk=0.3)
CHANCE = np.array([[0.05, 0.02], [0.02, 0.06]])
WORLD = np.random.default_rng(4)


def network(people=40, days=60, chance=CHANCE, **changes):
    group = np.arange(people) * len(chance) // people
    names = tuple(str(place) for place in range(len(chance)))
    return replace(Network(names, group, np.ones((days, people), bool), np.array(chance, float)), **changes)


def crowd(people, contacts, days=1, **changes):
    """People of one group who have this many contacts a day on average."""
    return network(people, days, [[contacts / (people - 1)]], **changes)


def growth(early):
    days = np.arange(1, early.shape[1] + 1)
    roots = np.linspace(-1, 1, 200_001)
    return roots[np.abs(np.exp(-np.outer(roots, days)) @ early.sum(0) - 1).argmin()]


def by_hand(chance, persistence, risk):
    """Add up every history of contacts and infections of one pair."""
    found = np.zeros(len(risk))
    for met in product((True, False), repeat=len(risk)):
        path = chance if met[0] else 1 - chance
        for before, now in zip(met, met[1:], strict=False):
            path *= persistence * (before == now) + (1 - persistence) * (chance if now else 1 - chance)
        spared = 1.0
        for day, contact in enumerate(met):
            found[day] += path * spared * contact * risk[day]
            spared *= 1 - contact * risk[day]
    return found


@pytest.mark.parametrize("chance", [0, 0.2, 0.9, 1])
@pytest.mark.parametrize("persistence", [0, 0.6, 1])
def test_first_infection_against_every_history(chance, persistence):
    risk = np.array([[0.1, 0.5, 0.9, 0.3, 1.0], [0, 0, 0.4, 0, 0.2]])
    found = first_infection(np.array([chance, 0.5]), persistence, risk)
    for course, place in product(range(2), range(2)):
        assert found[course, place] == pytest.approx(by_hand((chance, 0.5)[place], persistence, risk[course]), abs=1e-14)


def every_day(epidemic, generator):
    """Draw every contact of every day, and pass the infection along. It uses nothing from the module but the parameters."""
    course, people = epidemic.course, epidemic.network.group.size
    edges = epidemic.network.draw(generator)
    infected, symptoms, infector = np.full(people, 10**6), np.zeros(people, int), np.full(people, NEVER)
    alone = generator.random(people) < course.isolated

    def infect(who, day):
        infected[who] = day
        time = generator.random(len(who)) + generator.gamma(course.incubation_shape, course.incubation_mean / course.incubation_shape, len(who))
        symptoms[who] = day + np.floor(time).astype(int)

    infect(generator.permutation(people)[: epidemic.first_cases], 0)
    for day in range(1, edges.n_days):
        today = edges.day == day
        new: dict[int, list[int]] = {}
        for one, other in ((edges.left[today], edges.right[today]), (edges.right[today], edges.left[today])):
            since = day - symptoms[one]
            risk = course.risk * np.exp(-(((since - course.peak) / course.sd) ** 2) / 2)
            risk[alone[one] & (since >= course.isolation_delay)] = 0
            passed = (infected[one] < day) & (infected[other] > day) & (generator.random(len(one)) < risk)
            for source, person in zip(one[passed].tolist(), other[passed].tolist(), strict=True):
                new.setdefault(person, []).append(source)
        infect(np.array(sorted(new), int), day)
        for person, sources in new.items():
            infector[person] = generator.choice(sources)
    never = infected == 10**6
    return EpidemicDraw(np.where(never, NEVER, infected), np.where(never, NEVER, symptoms), infector)


SETTINGS = {
    "plain": Epidemic(network(), COURSE, 2),
    "persistence": Epidemic(network(persistence=0.8), COURSE, 2),
    "activity": Epidemic(network(activity=WORLD.gamma(1, 1, 40)), COURSE, 2),
    "isolation": Epidemic(network(), replace(COURSE, isolated=0.7, isolation_delay=1), 2),
    "many could infect one person": Epidemic(network(12, 60, [[1.0]]), replace(COURSE, risk=0.1), 6),
    "all": Epidemic(network(persistence=0.8, activity=WORLD.gamma(1, 1, 40)), replace(COURSE, isolated=0.7, isolation_delay=-1), 3),
}


@pytest.mark.parametrize("name", SETTINGS)
def test_epidemics_match_a_loop_over_every_contact(name):
    epidemic, repetitions = SETTINGS[name], 500
    looks = np.array([3, 6, 10, 15, 25, 59])

    def count(infected):
        return ((infected[:, None] != NEVER) & (infected[:, None] <= looks)).sum(0)

    ours = np.array([count(epidemic.draw(rng.stream(1, number, "ours")).infected) for number in range(repetitions)])
    theirs = np.array([count(every_day(epidemic, rng.stream(1, number, "theirs")).infected) for number in range(repetitions)])
    error = ((ours.var(0) + theirs.var(0)) / repetitions) ** 0.5
    assert np.all(np.abs(ours.mean(0) - theirs.mean(0)) < 4 * error)
    assert stats.ks_2samp(ours[:, -1], theirs[:, -1]).pvalue > 1e-3
    assert 6 < ours[:, -1].mean() < 0.95 * epidemic.network.group.size or name.startswith("many")


def uneven_ties(people=36):
    """People who are all different. Some meet every day for certain, some often, most rarely, and some never."""
    generator = np.random.default_rng(7)
    chance = np.triu(generator.choice([0, 0.01, 0.03, 0.5, 1], (people, people), p=[0.3, 0.36, 0.3, 0.02, 0.02]) * 1.0, 1)
    return Network(tuple(map(str, range(people))), np.arange(people), np.ones((60, people), bool), chance + chance.T, 0.5)


MIXED = {
    "all different": Epidemic(uneven_ties(), replace(COURSE, isolated=0.5), 3),
    "certain to infect": Epidemic(uneven_ties(), replace(COURSE, risk=1.0, isolated=0.8, isolation_delay=-2), 1),
    "groups and activity": SETTINGS["all"],
    "crowded": Epidemic(network(12, 60, [[1.0, 0.6], [0.6, 0.9]], persistence=0.4, activity=np.arange(1, 13) / 4), replace(COURSE, risk=0.15), 4),
}
# Ways to draw, by the constants that choose between them. Each must give the same distribution.
WAYS = {
    "as chosen": {},
    "every pair": {"LISTED": -1},
    "attempts": {"LISTED": 100},
    "attempts at a common hazard": {"LISTED": 100, "CLASSES": 1, "TABLE": 0, "STEPS": 4, "LOWEST": 0.01},
    "every pair with its own hazard": {"LISTED": -1, "CLASSES": 1, "TABLE": 0},
    "a few pairs at once": {"BLOCK": 50, "BATCH": 20},
}


def fresh(epidemic, way, monkeypatch):
    """Return a copy that has prepared nothing yet, to be drawn in this way."""
    for name, value in WAYS[way].items():
        monkeypatch.setattr(module, name, value)
    return replace(epidemic)


def describe(epidemic, drawn):
    """Return totals of one epidemic: how many by some days, when, by whom, and how long after the infector."""
    infected, symptoms, infector = drawn
    later = np.flatnonzero(infected > 0)
    source, half = infector[later], infected.size // 2
    late = [(infected <= day)[infected != NEVER].sum() for day in (3, 6, 10, 15, 25, 59)]
    between = [f(after[later] - after[source]) for after in (infected, symptoms) for f in (np.sum, lambda days: np.sum(days**2))]
    who = [(infected[source] == 0).sum(), (source < half).sum(), (later < half).sum(), ((source < half) & (later < half)).sum()]
    counts = np.bincount(source, minlength=infected.size)
    return [*late, *between, *who, (infected[later] < symptoms[source]).sum(), (counts**2).sum(), symptoms[infected != NEVER].sum()]


@pytest.fixture(scope="module")
def simulated():
    """Totals of 800 epidemics in each setting, from every contact."""
    return {name: np.array([describe(e, every_day(e, rng.stream(11, n, "theirs"))) for n in range(800)]) for name, e in MIXED.items()}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", MIXED)
def test_every_way_to_draw_matches_a_loop_over_every_contact(name, way, simulated, monkeypatch):
    epidemic, theirs = fresh(MIXED[name], way, monkeypatch), simulated[name]
    ours = np.array([describe(epidemic, epidemic.draw(rng.stream(11, number, "ours"))) for number in range(800)])
    error = ((ours.var(0) + theirs.var(0)) / 800) ** 0.5
    # There are 408 of these comparisons. At 4 errors, one of them would fail by chance for about 1% of seeds.
    assert np.all(np.abs(ours.mean(0) - theirs.mean(0)) <= 4.5 * error)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", MIXED)
def test_first_attempts_fall_on_the_right_days(name, way, monkeypatch):
    """Everyone is a case at once, so that each pair of people, course and day is seen often."""
    epidemic, people = fresh(MIXED[name], way, monkeypatch), MIXED[name].network.group.size
    weight, _, risk = epidemic.course.kinds()
    some = np.argsort(weight)[-6:]
    generator, seen = rng.stream(12, 0, name + way), np.zeros((people, people, risk.shape[1] + 1))
    course = np.resize(some, people)
    for _ in range(200):
        first = np.full((people, people), risk.shape[1] + 1)
        for left, right, wait in epidemic._attempts(np.arange(people), course, np.arange(people) % 5 != 0, generator):
            np.minimum.at(first, (left, right), wait)
        np.add.at(seen, (*np.indices(first.shape), first - 1), 1)
    one, other = np.indices((people, people))
    chance = epidemic.network.chance(one, other)
    expected = np.stack([first_infection(row, epidemic.network.persistence, risk[[way]])[0] for row, way in zip(chance, course, strict=True)])
    expected[:, ::5] = 0  # These are not free.
    assert not seen[:, ::5, :-1].any()
    seen, left_over = seen[..., :-1], 200 * expected * (1 - expected)
    assert not seen[expected == 0].any()
    # By case and day, by other person and day, and by course and size of the chance.
    level = np.digitize(chance, [0.02, 0.1, 0.55, 0.99])
    for total in (
        lambda table: table.sum(1),
        lambda table: table.sum(0),
        lambda table: np.stack([table[(course[:, None] == way) & (level == place)].sum(0) for way in some for place in range(5)]),
    ):
        spread = total(left_over)
        gap = (total(seen) - 200 * total(expected))[spread > 5] / spread[spread > 5] ** 0.5
        assert gap.size > 30
        assert np.abs(gap).max() < 5
        assert np.mean(gap**2) < 1 + 4 * (2 / gap.size) ** 0.5


ONE_DAY = Course(incubation_mean=1e-4, incubation_shape=30, peak=1, sd=0.02, risk=1.0)  # Infects on the next day only.


@pytest.mark.parametrize("way", WAYS)
def test_two_who_infect_someone_on_one_day_are_equally_likely_to_be_first(way, monkeypatch):
    """Even if one of them meets that person far more often. Counting attempts and not people would favor it."""
    chance = np.array([[0, 0, 0.9], [0, 0, 0.3], [0.9, 0.3, 0]])
    epidemic = fresh(Epidemic(Network(("a", "b", "c"), np.arange(3), np.ones((2, 3), bool), chance), ONE_DAY, 2), way, monkeypatch)
    sources = []
    for number in range(9000):
        infected, _, infector = epidemic.draw(rng.stream(13, number, "draw"))
        if infected[2] != 0:
            sources.append(infector[2])
    observed = [sources.count(source) for source in (0, 1, NEVER)]
    expected = np.array([0.9 * 0.7 + 0.9 * 0.3 / 2, 0.1 * 0.3 + 0.9 * 0.3 / 2, 0.1 * 0.7])
    assert sum(observed) > 2800
    assert stats.chisquare(observed, sum(observed) * expected).pvalue > 1e-3


@pytest.mark.parametrize("way", WAYS)
def test_certain_infections_go_round_a_ring_one_person_a_day(way, monkeypatch):
    ring = replace(listed([(place, (place + 1) % 9) for place in range(9)], 9), present=np.ones((4, 9), bool))
    epidemic = fresh(Epidemic(ring, ONE_DAY), way, monkeypatch)
    for number in range(20):
        infected, symptoms, infector = epidemic.draw(rng.stream(14, number, "draw"))
        steps = np.abs(np.arange(9) - np.flatnonzero(infected == 0)[0])
        steps = np.minimum(steps, 9 - steps)
        # The calendar has four days, so the person on the other side of the ring is never reached.
        assert np.array_equal(infected, np.where(steps < 4, steps, NEVER))
        assert np.array_equal(symptoms, infected)
        later = infected > 0
        assert np.array_equal(steps[infector[later]], steps[later] - 1)
        assert np.all(infector[~later] == NEVER)


def test_a_calendar_of_more_than_256_days():
    ring = replace(listed([(place, (place + 1) % 620) for place in range(620)], 620), present=np.ones((300, 620), bool))
    infected, _, _ = Epidemic(ring, ONE_DAY).draw(rng.stream(15, 0, "draw"))
    assert np.bincount(infected + 1).tolist() == [620 - 599, 1, *[2] * 299]


def test_blocks_go_through_every_item_once(monkeypatch):
    monkeypatch.setattr(module, "BLOCK", 4)
    sizes = np.array([3, 9, 1, 4])
    entry, place = np.concatenate(list(module._blocks(sizes)), 1)
    assert np.array_equal(entry, np.repeat(np.arange(4), sizes))
    assert place.tolist() == [*range(3), *range(9), 0, *range(4)]
    assert not list(module._blocks(np.zeros(0, int)))


@pytest.mark.parametrize("persistence", [0, 0.6, 1])
def test_hazards_rise_with_the_chance_of_a_contact_on_every_day(persistence):
    """So the hazard of the most active people in a class is a limit for the others."""
    chance = np.r_[0, np.geomspace(1e-9, 1, 300)]
    up_to = hazard(chance[:, None], persistence, np.random.default_rng(1).random((20, 12)) * 0.6)
    assert np.all(np.diff(np.diff(up_to, prepend=0), axis=0) > -1e-12)
    assert hazard(np.ones(1), persistence, np.array([[0.5, 1.0, 0.2]])) == pytest.approx(np.array([[np.log(2), np.inf, np.inf]]))


def test_people_who_all_differ_need_little_memory():
    people, generator = 6000, np.random.default_rng(1)
    epidemic = Epidemic(network(people, 120, CHANCE / 60, activity=generator.gamma(0.5, 2, people) + 1e-9), COURSE, 20)
    tracemalloc.start()
    drawn = epidemic.draw(rng.stream(1, 0, "draw"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.count_nonzero(drawn.infected != NEVER) > 1000
    # A table of chances by pair, course and day would need hundreds of gigabytes.
    assert peak < 200e6


def test_smaller_batches_need_less_memory_when_everyone_infects_many(monkeypatch):
    peak = []
    for batch in (2**40, 2**17):
        monkeypatch.setattr(module, "BATCH", batch)
        tracemalloc.start()
        Epidemic(network(3000, 30, [[1.0]]), replace(COURSE, risk=0.1), 10).draw(rng.stream(1, 0, "draw"))
        peak.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peak[1] < 0.7 * peak[0]


def reed_frost(people, chance):
    """Chance that one case leads to each number of others, if everyone meets and is infectious once."""
    others = people - 1
    return np.array([comb(others, size) * _within(size, chance) * (1 - chance) ** ((size + 1) * (others - size)) for size in range(people)])


def _within(infected, chance):
    """Chance that one case ends up infecting all of ``infected`` others who meet only each other and the case."""
    return 1 - sum(comb(infected, less) * _within(less, chance) * (1 - chance) ** ((less + 1) * (infected - less)) for less in range(infected))


def test_final_size_matches_the_reed_frost_chain():
    # Infectious on the day of symptoms only. When that is cannot change who is infected in the end.
    course = Course(incubation_mean=6, incubation_shape=30, peak=0, sd=0.05, risk=0.4)
    assert course.incubation()[0] < 1e-6
    epidemic = Epidemic(network(4, 80, [[1.0]]), course)
    sizes = [np.count_nonzero(epidemic.draw(rng.stream(2, number, "draw")).infected != NEVER) - 1 for number in range(6000)]
    expected = reed_frost(4, 0.4)
    assert expected.sum() == pytest.approx(1)
    assert stats.chisquare(np.bincount(sizes, minlength=4), 6000 * expected).pvalue > 1e-3


def test_incubation_is_that_of_the_gamma_distribution():
    chance = COURSE.incubation()
    assert chance.sum() == pytest.approx(1)
    # Counting whole days between two moments is right on average.
    assert chance @ np.arange(len(chance)) == pytest.approx(5.8, abs=1e-6)


def expected_risk(course):
    """Average risk of a contact on each day since infection, by a sum over incubation periods."""
    chance, day = course.incubation(), np.arange(1, 80)
    since = day - np.arange(len(chance))[:, None]
    return chance @ (course.risk * np.exp(-(((since - course.peak) / course.sd) ** 2) / 2))


def test_early_with_many_people_and_new_contacts_is_contacts_times_risk():
    early = Epidemic(crowd(200_000, 5), COURSE).early()
    assert early.sum(0) == pytest.approx(5 * expected_risk(COURSE)[: early.shape[1]], rel=1e-3, abs=1e-9)


def always_met(course):
    """Chance of infecting someone whom one meets every day, by hand."""
    chance = course.incubation()
    since = np.arange(1, 80) - np.arange(len(chance))[:, None]
    return 1 - chance @ np.prod(1 - course.risk * np.exp(-(((since - course.peak) / course.sd) ** 2) / 2), 1)


@pytest.mark.parametrize("people", [2, 3, 6])
def test_early_with_the_same_contacts_for_good(people):
    """Everyone meets everyone daily. A typical case cannot infect itself or the person who infected it."""
    early = Epidemic(network(people, 1, [[1.0]]), COURSE).early()
    assert early.sum() == pytest.approx((people - 2) * always_met(COURSE))


def lasting(people, friends, generator):
    """People who meet the same others every day, and nobody else. Each has this many friends."""
    met = np.zeros((people, people))
    for step in range(1, friends // 2 + 1):
        # Rings in random order, so that friends of friends are rarely friends.
        order = generator.permutation(people)
        met[order, np.roll(order, step)] = met[np.roll(order, step), order] = 1
    return Network(tuple(map(str, range(people))), np.arange(people), np.ones((70, people), bool), met)


def test_early_with_friends_who_are_met_every_day():
    """Four friends each: the first case can infect four people, and every later one only three."""
    course = replace(COURSE, risk=0.12)
    epidemic = Epidemic(lasting(800, 4, np.random.default_rng(1)), course)
    assert epidemic.early().sum() == pytest.approx(3 * always_met(course), rel=0.01)
    infects = []
    for number in range(200):
        drawn = epidemic.draw(rng.stream(8, number, "draw"))
        # Follow people infected by the first case. Few have been infected by then.
        second = np.flatnonzero((drawn.infected > 0) & (drawn.infector == np.flatnonzero(drawn.infected == 0)[0]))
        infects += [np.count_nonzero(drawn.infector == person) for person in second]
    assert np.mean(infects) == pytest.approx(3 * always_met(course), abs=4 * np.std(infects) / len(infects) ** 0.5)
    assert np.std(infects) / len(infects) ** 0.5 < 0.08


def test_early_when_friend_counts_differ():
    """Each A meets five Bs every day, and each B meets three As. A case can infect four or two people besides its infector."""
    known = np.zeros((160, 160))
    for place in range(300):
        one, other = place // 5, 60 + place % 100
        known[one, other] = known[other, one] = 1
    assert set(known[:60].sum(1)) == {5}
    assert set(known[60:].sum(1)) == {3}
    network = Network(tuple(map(str, range(160))), np.arange(160), np.ones((1, 160), bool), known)
    # Cases among A come from B and the other way round. In steady growth there are sqrt(4 / 2) times as many among B.
    among_b = 2**0.5 / (1 + 2**0.5)
    assert Epidemic(network, COURSE).early().sum() == pytest.approx((4 * (1 - among_b) + 2 * among_b) * always_met(COURSE), rel=1e-6)


def test_early_of_people_who_infect_nobody():
    assert Epidemic(network(2, 5, [[1.0]]), COURSE).early().sum() == 0
    assert Epidemic(network(1, 5, [[0.5]]), COURSE).early().sum() == 0


def listed(ties, people, **changes):
    """People in groups of one who meet every day if they are tied, and never otherwise."""
    met = np.zeros((people, people))
    for one, other in ties:
        met[one, other] = met[other, one] = 1
    return Network(tuple(map(str, range(people))), np.arange(people), np.ones((5, people), bool), met, **changes)


WITHOUT_LOOPS = {
    "two couples": listed([(0, 1), (2, 3)], 4),
    "a chain": listed([(place, place + 1) for place in range(6)], 7),
    "one person at the center": listed([(0, other) for other in range(1, 9)], 9),
    "couples by group": Network(("a", "b"), np.array([0, 0, 1, 1]), np.ones((5, 4), bool), np.eye(2)),
}


@pytest.mark.parametrize("name", WITHOUT_LOOPS)
@pytest.mark.parametrize("persistence", [0, 0.6])
@pytest.mark.parametrize("risk", [0.035, 1.0])
def test_nothing_grows_without_a_loop(name, persistence, risk):
    """Every line of infections ends. The first of these once searched forever for the rate at which cases fall."""
    epidemic = Epidemic(replace(WITHOUT_LOOPS[name], persistence=persistence), replace(COURSE, risk=risk))
    assert not epidemic.early().any()
    assert np.isnan(early_growth(epidemic.early()))


def test_a_single_loop_passes_the_infection_on_to_one_other():
    ring = [(place, (place + 1) % 9) for place in range(9)]
    alone = Epidemic(listed(ring, 9), COURSE).early()
    assert alone.sum() == pytest.approx(always_met(COURSE), rel=1e-6)
    # Couples beside the ring change nothing: their infections end.
    assert Epidemic(listed([*ring, (9, 10), (11, 12)], 13), COURSE).early() == pytest.approx(alone, abs=1e-8)


@pytest.mark.parametrize("total", [0.5, 1e-4])
def test_the_search_for_a_falling_rate_ends(total):
    assert growth_rate(lambda rate: total * np.exp(-5 * rate), total, 1e-12) == pytest.approx(np.log(total) / 5)
    for never in (lambda rate: 1e-16, lambda rate: np.nan):
        with pytest.raises(ValueError, match="too few"):
            growth_rate(never, total, 1e-12)


def test_early_with_very_little_risk():
    course = replace(COURSE, incubation_mean=12, risk=1e-6)
    early = Epidemic(crowd(500, 5), course).early()
    assert early.sum() == pytest.approx(5 * expected_risk(course).sum(), rel=0.01)


def test_nobody_is_favored_when_several_could_infect_someone_at_once():
    epidemic = Epidemic(network(12, 60, [[1.0]]), replace(COURSE, risk=0.4), 6)
    ranks = []
    for number in range(500):
        drawn = epidemic.draw(rng.stream(6, number, "draw"))
        first = np.flatnonzero(drawn.infected == 0)
        found = drawn.infector[drawn.infected > 0]
        ranks += np.searchsorted(first, found[np.isin(found, first)]).tolist()
    assert len(ranks) > 1500
    assert stats.chisquare(np.bincount(ranks, minlength=6)).pvalue > 1e-3


def test_people_are_infected_on_the_last_day_too():
    epidemic = Epidemic(network(200, 2, [[1.0]]), replace(COURSE, risk=1.0), 20)
    assert epidemic.draw(rng.stream(1, 0, "draw")).infected.max() == 1


def test_early_mixes_groups_by_who_is_infected():
    course = replace(COURSE, risk=0.02)
    epidemic = Epidemic(network(3000, 1, np.array([[0.004, 0.001], [0.001, 0.002]])), course)
    early = epidemic.early()
    rate, days = growth(early), np.arange(1, early.shape[1] + 1)
    # With rare contacts a kind infects in proportion to its contacts. Discount each day by the growth rate.
    infects = np.array([[0.004, 0.001], [0.001, 0.002]]) * 1500 * (expected_risk(course)[: len(days)] @ np.exp(-rate * days))
    assert np.linalg.eigvals(infects).max() == pytest.approx(1, abs=2e-3)
    values, vectors = np.linalg.eig(infects.T)
    cases = vectors[:, values.argmax()] / vectors[:, values.argmax()].sum()
    contacts = cases @ np.array([[6, 1.5], [1.5, 3]]).sum(1)
    assert early.sum() == pytest.approx(contacts * expected_risk(course).sum(), rel=3e-3)


@pytest.mark.parametrize("persistence", [0, 0.7])
def test_early_does_not_depend_on_how_people_are_listed(persistence):
    grouped = network(60, 1, persistence=persistence, activity=np.tile([0.5, 2, 5], 20))
    # The same people, each in a group of one.
    one, other = np.indices((60, 60))
    chance = np.triu(grouped.chance(one, other), 1)
    chance += chance.T
    listed = Network(tuple(map(str, range(60))), np.arange(60), np.ones((1, 60), bool), chance, persistence)
    assert Epidemic(listed, COURSE).early() == pytest.approx(Epidemic(grouped, COURSE).early(), abs=1e-10)


def test_early_growth_is_seen_in_a_large_population():
    epidemic = Epidemic(crowd(200_000, 10, 45, persistence=0.6), replace(COURSE, risk=0.035), 30)
    rate = growth(epidemic.early())
    drawn = [epidemic.draw(rng.stream(3, number, "draw")).infected for number in range(60)]
    new = np.mean([np.bincount(infected[infected != NEVER], minlength=45) for infected in drawn], 0)
    # The first people were all infected on one day, so let their traces fade first.
    seen = np.log(new[32:39].sum() / new[18:25].sum()) / 14
    assert new.sum() < 0.05 * 200_000
    # In 480 outbreaks it was 0.002 below, as people begin to run out, with a simulation error of 0.0006 for 60 of them.
    assert seen == pytest.approx(rate, abs=0.005)


def test_isolation():
    epidemic = Epidemic(crowd(2000, 10), COURSE)
    alone = replace(epidemic, course=replace(COURSE, isolated=1.0))
    assert alone.early()[1].sum() == 0
    assert alone.early()[0] == pytest.approx(epidemic.early()[0], rel=0.05)
    assert replace(epidemic, course=replace(COURSE, isolation_delay=3)).early() == pytest.approx(epidemic.early())
    # One day later, the day of symptoms still counts.
    later = replace(epidemic, course=replace(COURSE, isolated=1.0, isolation_delay=1)).early()
    assert 0 < later[1].sum() < epidemic.early()[1].sum()


def test_draws_tell_a_consistent_story():
    epidemic = Epidemic(network(200, 80, persistence=0.5), COURSE, 3)
    infected, symptoms, infector = epidemic.draw(rng.stream(5, 0, "draw"))
    reached = infected != NEVER
    assert np.count_nonzero(infected == 0) == 3
    assert np.all(infector[infected == 0] == NEVER)
    assert np.all(infector[~reached] == NEVER)
    assert np.all(symptoms[~reached] == NEVER)
    later = infected > 0
    assert np.all(infected[infector[later]] < infected[later])
    assert np.all(symptoms[reached] >= infected[reached])
    assert all(values.dtype == int and values.shape == (200,) for values in (infected, symptoms, infector))


def test_no_risk_no_spread():
    epidemic = Epidemic(network(), replace(COURSE, risk=0.0), 2)
    assert epidemic.early().sum() == 0
    assert np.count_nonzero(epidemic.draw(rng.stream(1, 0, "draw")).infected != NEVER) == 2


def test_days_to_reach_by_hand():
    drawn = Epidemic(network(), COURSE).draw(rng.stream(1, 0, "draw"))._replace(infected=np.array([0, 9, NEVER, 4, NEVER]))
    assert [days_to_reach(drawn, share) for share in (0.1, 0.2, 0.4, 0.6)] == [0, 0, 4, 9]
    assert np.isnan(days_to_reach(drawn, 0.61))
    with pytest.raises(ValueError):
        days_to_reach(drawn, 0)


def test_epidemics_cross_processes():
    epidemic = SETTINGS["all"]
    copy = pickle.loads(pickle.dumps(epidemic))
    assert all(map(np.array_equal, copy.draw(rng.stream(1, 0, "draw")), epidemic.draw(rng.stream(1, 0, "draw"))))


@pytest.mark.parametrize("name", MIXED)
def test_the_same_generator_gives_the_same_epidemic(name):
    epidemic = MIXED[name]
    first = epidemic.draw(rng.stream(1, 0, "draw"))
    epidemic.draw(rng.stream(1, 1, "draw"))
    for again in (epidemic, replace(epidemic), replace(epidemic, network=replace(epidemic.network, group=epidemic.network.group.astype(np.int8)))):
        assert all(map(np.array_equal, first, again.draw(rng.stream(1, 0, "draw"))))
    assert not np.array_equal(first.infected, epidemic.draw(rng.stream(1, 1, "draw")).infected)


@pytest.mark.parametrize(
    "wrong", [{"sd": 0}, {"risk": 1.5}, {"isolated": -1}, {"isolation_delay": 0.5}, {"incubation_mean": np.inf}, {"peak": np.nan}]
)
def test_impossible_courses_are_refused(wrong):
    with pytest.raises(ValueError):
        replace(COURSE, **wrong)


def test_impossible_epidemics_are_refused():
    away = np.ones((60, 40), bool)
    away[3, 2] = False
    with pytest.raises(ValueError, match="present"):
        Epidemic(network(present=away), COURSE)
    with pytest.raises(ValueError, match="first_cases"):
        Epidemic(network(), COURSE, 41)
    with pytest.raises(ValueError, match="200 days"):
        Epidemic(network(), replace(COURSE, incubation_mean=80)).early()
