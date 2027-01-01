import pickle
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from socialsim import DailyEdges, Network, rng
from socialsim.network import check_seen, count_by_group, edge_codes

FOUR = Network(("a", "b"), np.array([0, 0, 1, 1]), np.ones((3, 4), bool), np.array([[0.4, 0.1], [0.1, 0.3]]))
AWAY = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]], bool)  # Person 1 is absent on the middle day.
CROWD = Network(("a", "b", "c"), np.repeat([0, 1, 2], [15, 20, 25]), np.ones((8, 60), bool), np.full((3, 3), 0.2) + 0.2 * np.eye(3))


def rows(edges):
    return list(zip(edges.day.tolist(), edges.left.tolist(), edges.right.tolist(), strict=True))


def draws(network, number, seed=1):
    return [network.draw(rng.stream(seed, repetition, "contacts")) for repetition in range(number)]


def met(network, number, seed=1):
    """Return who met, [repetition, D, N, N], for left < right."""
    found = np.zeros((number, *network.present.shape, network.group.size), bool)
    for repetition, edges in enumerate(draws(network, number, seed)):
        found[repetition, edges.day, edges.left, edges.right] = True
    return found


def expected_by_hand(network, visibility=None):
    """Add up every pair that could meet, one at a time, without the library's own formula."""
    table = np.zeros((len(network.present), len(network.groups), len(network.groups)))
    weights = np.ones(network.group.size) if network.activity is None else network.activity
    seen = np.ones(network.present.shape) if visibility is None else visibility
    for day, here in enumerate(network.present):
        for left, right in combinations(np.flatnonzero(here), 2):
            one, other = network.group[left], network.group[right]
            base = network.probability[one, other]
            odds = base / (1 - base) * weights[left] * weights[right] if base < 1 else np.inf
            contacts = (odds / (1 + odds) if base < 1 else 1) * seen[day, left] * seen[day, right]
            table[day, one, other] += contacts / 2
            table[day, other, one] += contacts / 2
    return table


def test_four_people_by_hand():
    # One pair within each group and four between them, half in each direction.
    assert FOUR.expected() == pytest.approx(np.array([[[0.4, 0.2], [0.2, 0.3]]] * 3))
    away = replace(FOUR, present=AWAY).expected()
    assert away[[0, 2]] == pytest.approx(FOUR.expected()[[0, 2]])
    assert away[1] == pytest.approx(np.array([[0, 0.1], [0.1, 0.3]]))


def test_uneven_activity_by_hand():
    network = replace(FOUR, probability=np.full((2, 2), 0.5), activity=np.array([0.5, 2, 0.5, 2]))
    assert network.expected()[0] == pytest.approx(np.array([[0.5, 1], [1, 0.5]]))


@pytest.mark.parametrize("weights", [None, np.random.default_rng(1).gamma(0.5, 2, 60)])
def test_expected_contacts_match_every_pair_added_up(weights):
    here = np.random.default_rng(2).random((8, 60)) < 0.7
    network = replace(CROWD, present=here, activity=weights)
    assert network.expected() == pytest.approx(expected_by_hand(network))


ACTIVITY = {
    "nobody differs": None,
    "all alike, and not one": np.full(50, 3.0),
    "four levels": np.array([0.01, 0.5, 1, 30])[np.random.default_rng(11).integers(0, 4, 50)],
    "all differ": np.random.default_rng(12).gamma(0.5, 2, 50),
}


@pytest.mark.parametrize("name", ACTIVITY)
@pytest.mark.parametrize("seen", ["everyone", "some"])
@pytest.mark.parametrize("block", [1, 200, 2**18])
def test_expected_contacts_by_kind_of_people_match_every_pair_added_up(monkeypatch, name, seen, block):
    """Groups of 1 to 24 people and one of nobody, in mixed order. Some never meet and some always do."""
    generator = np.random.default_rng(13)
    group = generator.permutation(np.repeat([0, 2, 3, 4], [24, 15, 1, 10]))
    chance = np.array([[0.3, 0.5, 0.1, 0.2, 0], [0.5] * 5, [0.1, 0.5, 1, 0.7, 0.05], [0.2, 0.5, 0.7, 0.4, 1], [0, 0.5, 0.05, 1, 0]])
    here = generator.random((5, 50)) < 0.7
    here[3] = False
    here[4] = True
    # Rounded, so that some people are certain to be seen and some are never seen.
    visibility = None if seen == "everyone" else generator.random((5, 50)).round(1)
    network = Network(("a", "b", "c", "d", "e"), group, here, chance, activity=ACTIVITY[name])
    monkeypatch.setattr("socialsim.network.BLOCK_PAIRS", block)
    found, by_hand = network.expected(visibility), expected_by_hand(network, visibility)
    np.testing.assert_allclose(found, by_hand, rtol=1e-12, atol=0)
    assert np.array_equal(found, found.swapaxes(1, 2))
    assert found[:3].sum() > 40


def test_very_uneven_visibility_keeps_every_digit():
    """Half of the squared total minus the squares would keep 7 digits on the first day here, and none on the last."""
    crowd = Network(("a",), np.zeros(4, int), np.ones((4, 4), bool), np.array([[1.0]]))
    visibility = np.array([[1, 1e-9, 1e-17, 0], [1e-9, 1e-17, 1, 1], [0.1, 0, 0, 0], [0.1, 1e-200, 0, 0]])
    found = crowd.expected(visibility)[:, 0, 0]
    np.testing.assert_allclose(found, expected_by_hand(crowd, visibility)[:, 0, 0], rtol=1e-12, atol=0)
    assert found[2] == 0  # Only one of them can be seen, and nobody meets themselves.


def test_nobody_is_expected_to_meet_themselves():
    generator = np.random.default_rng(14)
    here = np.eye(30, dtype=bool)  # One person is there each day.
    for weights in (None, np.repeat([0.5, 2], 15), generator.gamma(0.5, 2, 30)):
        network = Network(("a", "b"), np.arange(30) % 2, here, np.array([[0.9, 1], [1, 0.3]]), activity=weights)
        assert not network.expected(generator.random((30, 30))).any()


def test_expected_contacts_match_the_number_of_pairs():
    size = np.array([15, 20, 25])
    possible = np.outer(size, size) / 2 - np.diag(size / 2)
    assert CROWD.expected()[0] == pytest.approx(CROWD.probability * possible)


def test_chances_of_zero_and_one_stay_exact():
    network = replace(FOUR, probability=np.array([[1, 0], [0, 1.0]]), activity=np.array([1e-9, 1e9, 1e-300, 1]))
    assert all(rows(edges) == [(day, *pair) for day in range(3) for pair in ((0, 1), (2, 3))] for edges in draws(network, 20))


def test_no_persistence_draws_every_day_afresh():
    found = met(FOUR, 4000)[:, :, [0, 0, 2], [1, 2, 3]]
    chance = np.array([0.4, 0.1, 0.3])
    both = (found[:, 0] & found[:, 1]).mean(0)
    assert np.all(np.abs(found.mean(0) - chance) < 5 * (chance / 4000) ** 0.5)
    assert np.all(np.abs(both - chance**2) < 5 * (chance**2 / 4000) ** 0.5)


def test_full_persistence_repeats_the_first_day_until_someone_leaves():
    assert all(len({(left, right) for _, left, right in rows(edges)}) * 3 == len(edges.day) for edges in draws(replace(FOUR, persistence=1), 30))
    found = met(replace(FOUR, persistence=1, present=AWAY), 4000)
    assert not found[:, 1, 1].any()
    assert not found[:, 1, 0, 1].any()
    assert np.array_equal(found[:, 0, 2, 3], found[:, 2, 2, 3])
    # The pair (0, 1) starts afresh on the last day, so it forgets the first.
    first, last = found[:, 0, 0, 1], found[:, 2, 0, 1]
    assert (first & last).mean() == pytest.approx(0.4**2, abs=5 * (0.16 * 0.84 / 4000) ** 0.5)


@pytest.mark.parametrize("persistence", [0.25, 0.64])
def test_persistence_repeats_contacts_and_leaves_their_number_alone(persistence):
    found = met(replace(FOUR, persistence=persistence), 6000)[:, :, 0, 1]
    for day in range(3):
        assert found[:, day].mean() == pytest.approx(0.4, abs=5 * (0.24 / 6000) ** 0.5)
    for day in range(2):
        for before, chance in ((True, persistence + (1 - persistence) * 0.4), (False, (1 - persistence) * 0.4)):
            after = found[found[:, day] == before, day + 1]
            assert after.mean() == pytest.approx(chance, abs=5 * (chance * (1 - chance) / after.size) ** 0.5)


def test_pairs_do_not_affect_each_other():
    counts = met(replace(FOUR, persistence=0.5), 6000)[:, 2]
    pairs = counts[:, *np.triu_indices(4, 1)].astype(float)
    correlation = np.corrcoef(pairs.T) - np.eye(6)
    assert np.abs(correlation).max() < 5 / 6000**0.5


@pytest.mark.parametrize("block", [1, 7, 2**18])
def test_the_block_size_changes_nothing(block):
    here = np.random.default_rng(3).random((8, 60)) < 0.8
    network = replace(CROWD, persistence=0.6, present=here, activity=np.random.default_rng(4).gamma(0.5, 2, 60))
    one, other = network.draw(rng.stream(1, 0, "x")), network.draw(rng.stream(1, 0, "x"), block=block)
    assert rows(one) == rows(other)
    assert len(one.day) > 1000


def test_even_activity_is_the_same_as_none():
    network = replace(CROWD, persistence=0.6)
    even = replace(network, activity=np.ones(60))
    assert np.array_equal(network.expected(), even.expected())
    assert rows(network.draw(rng.stream(1, 0, "x"))) == rows(even.draw(rng.stream(1, 0, "x")))


def test_one_persons_absence_leaves_other_pairs_alone():
    here = np.ones((8, 60), bool)
    here[2:4, 5] = False
    network = replace(CROWD, persistence=0.6)
    before, after = (rows(world.draw(rng.stream(1, 0, "x"))) for world in (network, replace(network, present=here)))
    assert [row for row in before if 5 not in row[1:]] == [row for row in after if 5 not in row[1:]]
    assert not any(day in (2, 3) and 5 in pair for day, *pair in after)


def test_names_of_people_and_order_of_groups_do_not_matter():
    generator = np.random.default_rng(5)
    here, order = generator.random((4, 60)) < 0.8, generator.permutation(60)
    chance = np.array([[0.4, 0.1, 0.2], [0.1, 0.3, 0.05], [0.2, 0.05, 0.5]])
    network = replace(CROWD, present=here, probability=chance, persistence=0.5, activity=generator.gamma(0.5, 2, 60))
    assert network.activity is not None
    moved = replace(network, group=network.group[order], present=here[:, order], activity=network.activity[order])
    assert moved.expected() == pytest.approx(network.expected())
    codes = np.array([2, 0, 1])  # Group 0 is now called 2, and so on.
    renamed = replace(network, group=codes[network.group], probability=chance[np.ix_(np.argsort(codes), np.argsort(codes))])
    assert renamed.expected()[:, codes][:, :, codes] == pytest.approx(network.expected())

    def repeats(world, seed):
        counts = [np.unique(edges.left * 60 + edges.right).size for edges in draws(world, 300, seed)]
        return np.mean(counts), np.var(counts) / 300

    means, errors = zip(*(repeats(world, seed) for seed, world in enumerate((network, moved, renamed))), strict=True)
    assert abs(means[0] - means[1]) < 5 * (errors[0] + errors[1]) ** 0.5
    assert abs(means[0] - means[2]) < 5 * (errors[0] + errors[2]) ** 0.5


def test_contacts_are_counted_once():
    edges = DailyEdges(np.array([0, 0, 2]), np.array([0, 0, 2]), np.array([1, 2, 3]), n_days=3, n_people=5)
    counts = count_by_group(edges, np.array([0, 0, 1, 1, 1]), 2)
    assert counts.tolist() == [[[1, 0.5], [0.5, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 1]]]
    assert np.diff(edge_codes(edges)).min() > 0


def test_edges_at_the_limits_are_accepted():
    empty = DailyEdges(np.array([]), np.array([]), np.array([]), n_days=2, n_people=3)
    assert count_by_group(empty, np.array([0, 1, 1]), 2).tolist() == np.zeros((2, 2, 2)).tolist()
    last = DailyEdges(np.array([1]), np.array([1]), np.array([2]), n_days=2, n_people=3)
    assert rows(last) == [(1, 1, 2)]
    alone = Network(("a",), np.array([0]), np.ones((2, 1), bool), np.array([[0.5]]))
    assert rows(alone.draw(rng.stream(1, 0, "x"))) == []
    assert alone.expected().tolist() == [[[0]], [[0]]]


@pytest.mark.parametrize(
    ("day", "left", "right", "message"),
    [
        ([2], [0], [1], "n_days"),
        ([-1], [0], [1], "n_days"),
        ([0], [0], [3], "n_people"),
        ([0], [1], [1], "left < right"),
        ([0], [2], [1], "left < right"),
        ([0], [-1], [1], "left < right"),
        ([0, 0], [0, 0], [1, 1], "without repeats"),
        ([1, 0], [0, 0], [1, 1], "sorted"),
        ([0, 0], [0, 0], [2, 1], "sorted"),
        ([0], [0], [1, 2], "one entry"),
        ([0.5], [0], [1], "whole numbers"),
    ],
)
def test_impossible_edges_are_refused(day, left, right, message):
    with pytest.raises(ValueError, match=message):
        DailyEdges(np.array(day), np.array(left), np.array(right), n_days=2, n_people=3)


@pytest.mark.parametrize("size", [{"n_days": 0, "n_people": 3}, {"n_days": 2, "n_people": 0}])
def test_an_empty_calendar_or_roster_is_refused(size):
    with pytest.raises(ValueError, match="at least 1"):
        DailyEdges(np.array([]), np.array([]), np.array([]), **size)


@pytest.mark.parametrize(
    "wrong",
    [
        {"groups": ("a", "a")},
        {"groups": ()},
        {"group": np.array([0, 0, 1, 2])},
        {"group": np.array([0, 0, -1, 1])},
        {"group": np.array([0, 0, 1])},
        {"group": np.array([0, 0, 1, 0.5])},
        {"present": np.ones((3, 5), bool)},
        {"present": np.ones((3, 4))},
        {"present": np.ones(4, bool)},
        {"probability": np.full((3, 3), 0.1)},
        {"probability": np.array([[0.1, 0.2], [0.3, 0.1]])},
        {"probability": np.array([[0.1, np.nan], [np.nan, 0.1]])},
        {"probability": np.full((2, 2), 1.1)},
        {"persistence": 1.5},
        {"persistence": np.nan},
        {"activity": np.ones(3)},
        {"activity": np.array([1, 1, 1, 0.0])},
        {"activity": np.array([1, 1, 1, np.inf])},
    ],
)
def test_impossible_networks_are_refused(wrong):
    with pytest.raises(ValueError):
        replace(FOUR, **wrong)


@pytest.mark.parametrize(
    ("here", "message"),
    [(AWAY[:, [1, 0, 2, 3]], "absent"), (AWAY[:, [0, 2, 1, 3]], "absent"), (AWAY[:2], "cover"), (AWAY[:, :3], "cover")],
)
def test_contacts_of_absent_people_are_refused(here, message):
    edges = DailyEdges(np.array([1]), np.array([0]), np.array([2]), n_days=3, n_people=4)
    check_seen(edges, AWAY)
    with pytest.raises(ValueError, match=message):
        check_seen(edges, here)


def test_nearly_symmetric_chances_are_refused():
    """Strong activity would turn this difference into 0.9 expected contacts in one order of people and 0 in the other."""
    with pytest.raises(ValueError, match="exactly symmetric"):
        Network(("a", "b"), np.array([0, 1]), np.ones((1, 2), bool), np.array([[0, 1e-9], [0, 0]]), activity=np.array([1e5, 1e5]))


def test_the_order_of_people_does_not_matter():
    generator = np.random.default_rng(3)
    group, activity = np.repeat([0, 1, 2], [3, 4, 5]), np.exp(generator.normal(0, 4, 12))
    chance, present = np.array([[0.5, 1e-9, 0], [1e-9, 0.2, 1], [0, 1, 0.3]]), generator.random((3, 12)) < 0.8
    order = generator.permutation(12)
    one = Network(("a", "b", "c"), group, present, chance, activity=activity)
    other = Network(("a", "b", "c"), group[order], present[:, order], chance, activity=activity[order])
    assert other.expected() == pytest.approx(one.expected(), rel=1e-12)


def test_attendance_that_only_repeats_is_kept_small_and_apart():
    once = np.ones((1, 60), bool)
    repeated = replace(CROWD, present=np.broadcast_to(once, (8, 60)))
    full = np.ones((8, 60), bool)
    plain = replace(CROWD, present=full)
    # Changing the caller's array changes neither network.
    once[:], full[:] = False, False
    assert repeated.present.base is not None
    assert repeated.present.base.size == 60
    assert repeated.present.all()
    assert plain.present.all()
    assert rows(repeated.draw(rng.stream(1, 0, "contacts"))) == rows(plain.draw(rng.stream(1, 0, "contacts")))
    assert np.array_equal(repeated.expected(), plain.expected())
    by_day = replace(CROWD, present=np.broadcast_to(np.arange(8)[:, None] < 5, (8, 60))).present
    assert np.array_equal(by_day.sum(1), [60] * 5 + [0] * 3)


@pytest.mark.parametrize("repeats", [True, False])
def test_a_network_sent_to_another_process_is_the_same_and_stays_small(repeats):
    here = np.random.default_rng(1).random((1 if repeats else 2000, 60)) < 0.8
    network = replace(CROWD, present=np.broadcast_to(here, (2000, 60)), activity=np.random.default_rng(2).gamma(0.5, 2, 60))
    one, other = np.arange(59), np.arange(1, 60)
    chance = network.chance(one, other)
    sent = pickle.dumps(network)
    assert len(sent) < 5000 if repeats else len(sent) > 60 * 2000
    back = pickle.loads(sent)
    assert np.array_equal(back.present, network.present)
    assert np.array_equal(back.chance(one, other), chance)
    assert network.activity is not None
    assert back.activity is not None
    assert np.array_equal(back.activity, network.activity)
    assert back.groups == network.groups


def test_a_network_with_other_activity_has_other_chances():
    """What is kept about activity belongs to one network."""
    network = replace(CROWD, activity=np.full(60, 2.0))
    people = np.array([0]), np.array([1])
    before = network.chance(*people)
    assert replace(network, activity=np.full(60, 4.0)).chance(*people) > before
    assert replace(network, activity=np.ones(60)).chance(*people) == CROWD.chance(*people)
    assert replace(network, activity=None).chance(*people) == CROWD.chance(*people)
