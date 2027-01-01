import tracemalloc
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from socialsim import Experiment, Network, NetworkCell, Pipeline, Reporting, SparseNetwork, rng
from socialsim.experiment import Analysis
from socialsim.manifest import describe
from socialsim.network import edge_codes
from socialsim.network_metrics import SameGroupShare
from socialsim.sparse_network import _FreshContacts

DAYS = 4
# Five kinds of people, by group, days on which they are there, and activity.
KIND_GROUP = np.array([0, 1, 0, 1, 0])
KIND_HERE = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 1], [1, 0, 1, 1, 1]], bool)
EACH = 60
CHANCES = {
    "usual": [[0.4, 0.1], [0.1, 0.7]],
    "certain, rare and never": [[1, 0.02], [0.02, 0]],
    "nearly certain": [[0.97, 0.3], [0.3, 0.05]],
}
ACTIVITIES = {"equal": None, "uneven": np.array([0.2, 3, 1, 8, 100])}


def kinds(chance, persistence, activity):
    """Return a network with many people of each kind. Every pair of the same two kinds has the same chances."""
    kind = np.random.default_rng(0).permutation(np.repeat(np.arange(5), EACH))
    weights = None if activity is None else activity[kind]
    return kind, SparseNetwork(("a", "b"), KIND_GROUP[kind], KIND_HERE[:, kind], np.array(chance, float), persistence, activity=weights)


def chance_of(history, here, fresh, persistence):
    """Work out the chance of one pair's history from the chances of each day, one day at a time."""
    total, before = 1.0, None
    for met, both in zip(history, here, strict=True):
        if not both:
            today, before = 0.0, None
        else:
            today = fresh if before is None else persistence * before + (1 - persistence) * fresh
            before = met
        total *= today if met else 1 - today
    return total


@pytest.mark.parametrize("most", [0, 1, 30], ids=["listed", "as chosen", "proposed"])
@pytest.mark.parametrize("persistence", [0, 0.64, 1])
@pytest.mark.parametrize("activity", ACTIVITIES)
@pytest.mark.parametrize("name", CHANCES)
def test_every_history_has_the_right_chance(monkeypatch, name, activity, persistence, most):
    monkeypatch.setattr("socialsim.sparse_network.MOST_PROPOSALS", most)
    kind, network = kinds(CHANCES[name], persistence, ACTIVITIES[activity])
    people, draws = kind.size, 12
    left, right = np.triu_indices(people, 1)
    pair = np.minimum(kind[left], kind[right]) * 5 + np.maximum(kind[left], kind[right])
    found = np.zeros((25, 2**DAYS))
    for number in range(draws):
        edges = network.draw(rng.stream(1, number, "x"))
        history = np.zeros((people, people), int)
        np.add.at(history, (edges.left, edges.right), 1 << edges.day)
        np.add.at(found, (pair, history[left, right]), 1)
    compared = 0
    given = ACTIVITIES[activity]
    weights = np.ones(5) if given is None else given
    for one, other in product(range(5), repeat=2):
        tries = found[one * 5 + other].sum()
        if not tries:
            continue
        base = np.array(CHANCES[name])[KIND_GROUP[one], KIND_GROUP[other]]
        odds = base * weights[one] * weights[other]
        fresh = odds / (odds + 1 - base) if base < 1 else 1.0
        for history in product((False, True), repeat=DAYS):
            expected = chance_of(history, KIND_HERE[:, one] & KIND_HERE[:, other], fresh, persistence)
            seen = found[one * 5 + other, sum(1 << day for day in range(DAYS) if history[day])]
            if expected in (0, 1):
                assert seen == expected * tries
            else:
                # Five standard errors, and a little more where few are expected.
                assert abs(seen - expected * tries) < 5 * (tries * expected * (1 - expected)) ** 0.5 + 5
            compared += 1
    assert compared == 15 * 2**DAYS


def crowded(**changes):
    generator = np.random.default_rng(3)
    network = SparseNetwork(
        ("a", "b", "c", "nobody"),
        generator.integers(0, 3, 300),
        generator.random((9, 300)) < 0.8,
        np.array([[0.02, 0.01, 0, 0.5], [0.01, 0.9, 0.005, 1], [0, 0.005, 0.01, 0.1], [0.5, 1, 0.1, 1]]),
        0.64,
        activity=generator.gamma(0.5, 2, 300),
    )
    return replace(network, **changes)


def codes(network, number=0, **options):
    return edge_codes(network.draw(rng.stream(1, number, "x"), **options))


def test_pairs_that_share_a_person_do_not_affect_each_other():
    chance = np.array([[0.3, 0.2], [0.2, 0.5]])
    network = SparseNetwork(("a", "b"), np.array([0, 0, 1, 1]), np.ones((2, 4), bool), chance, 0.5, activity=np.array([0.5, 2, 1, 3]))
    found = np.zeros((6000, 2, 4, 4))
    for number in range(6000):
        edges = network.draw(rng.stream(2, number, "x"))
        found[number, edges.day, edges.left, edges.right] = 1
    for day in range(2):
        correlation = np.corrcoef(found[:, day][:, *np.triu_indices(4, 1)].T) - np.eye(6)
        assert np.abs(correlation).max() < 5 / 6000**0.5


@pytest.mark.parametrize("block", [1, 1000])
def test_the_block_size_changes_nothing(block):
    small = SparseNetwork(("a", "b"), np.arange(30) % 2, np.ones((3, 30), bool), np.array([[0.9, 0.95], [0.95, 1]]), 0.5)
    for network in (small, crowded()) if block > 1 else (small,):
        assert np.array_equal(codes(network), codes(network, block=block))
        assert codes(network).size > 500


def test_one_persons_days_change_only_their_own_contacts():
    network = crowded()
    here = network.present.copy()
    here[3:6, 7] ^= True
    changed = np.setxor1d(codes(network), codes(replace(network, present=here)))
    left, right = changed // 300 % 300, changed % 300
    assert changed.size
    assert np.all((left == 7) | (right == 7))


def test_every_draw_takes_the_same_from_the_generator():
    nobody_meets = SparseNetwork(("a",), np.zeros(5, int), np.zeros((2, 5), bool), np.zeros((1, 1)))
    after = []
    for network in (crowded(), nobody_meets):
        generator = rng.stream(1, 0, "x")
        network.draw(generator)
        after.append(generator.random())
    other = rng.stream(1, 0, "x")
    other.bytes(16)
    assert after == [other.random()] * 2


def test_recording_does_not_change_who_meets():
    network = crowded()
    seen = np.random.default_rng(4).random(network.present.shape)
    cells = NetworkCell(network, np.ones(seen.shape)), NetworkCell(network, seen, Pipeline((Reporting(0.5),)))
    one, other = (cell.draw_edges(rng.stream(1, 0, "x")) for cell in cells)
    assert np.array_equal(edge_codes(one.latent), edge_codes(other.latent))
    assert one.recorded.day.size > 2 * other.recorded.day.size > 0


def test_expected_contacts_are_those_of_a_network_and_its_manifest_is_its_own():
    network = crowded()
    same = {name: getattr(network, name) for name in ("groups", "group", "present", "probability", "persistence", "activity")}
    usual = Network(**same)
    assert np.array_equal(network.expected(), usual.expected())
    described = describe(network)
    assert described.pop("sampler") == "proposals 2"
    assert described == describe(usual) | {"type": "SparseNetwork"}
    counts = [len(codes(crowded(), number)) for number in range(60)]
    assert np.mean(counts) == pytest.approx(network.expected().sum(), abs=5 * np.std(counts) / 60**0.5)


def test_an_experiment_gives_the_same_on_two_workers():
    cell = NetworkCell(crowded(), np.ones((9, 300)))
    experiment = Experiment({"sparse": cell}, {"share": Analysis(SameGroupShare())}, 6)
    one, two = (experiment.run(workers).estimates["sparse", "share"] for workers in (1, 2))
    assert np.array_equal(one, two, equal_nan=True)
    assert np.ptp(one[:, 0]) > 0


def test_a_very_active_group_does_not_hide_a_quiet_one():
    """Added up together, the activity of the second group would be lost in the last digits of the first."""
    activity = np.repeat([1e20, 1.0, 1e-20], 20)
    chance = np.where(np.eye(3, dtype=bool), [[1e-41, 0, 0], [0, 0.3, 0], [0, 0, 0.3]], 0)
    network = SparseNetwork(("loud", "usual", "quiet"), np.repeat([0, 1, 2], 20), np.ones((40, 60), bool), chance, activity=activity)
    edges = network.draw(rng.stream(1, 0, "x"))
    counts = np.bincount(edges.left // 20, minlength=3)
    expected = network.expected().sum(0).diagonal()
    assert expected[1] == pytest.approx(0.3 * 190 * 40)
    assert np.all(np.abs(counts - expected) <= 5 * expected**0.5)
    assert counts[0] > 400
    assert np.all(np.bincount(edges.left[edges.left // 20 == 1] - 20, minlength=19)[:10] > 0)


@pytest.mark.parametrize("activity", [1e200, 1e307, 1e-200])
def test_extreme_activity(activity):
    network = SparseNetwork(("a", "b"), np.repeat([0, 1], 30), np.ones((2, 60), bool), np.full((2, 2), 0.5), activity=np.repeat([activity, 1], 30))
    edges = network.draw(rng.stream(1, 0, "x"))
    usual = np.bincount(edges.left // 30 + edges.right // 30, minlength=3)
    sure = activity > 1
    assert usual[:2].tolist() == ([870, 1800] if sure else [0, 0])
    assert usual[2] == pytest.approx(435, abs=5 * 217.5**0.5)


def test_too_many_pairs_to_number_are_refused():
    people = 100_000
    day = np.zeros(1, bool)
    with pytest.raises(ValueError, match="too many pairs"):
        SparseNetwork(("a",), np.zeros(people, int), np.broadcast_to(day, (10**9, people)), np.zeros((1, 1)))


def dominated(people, top=None):
    """Return a day on which one person has nearly all of the activity, or as much as ``top``. Its mean is 1."""
    activity = np.full(people, 0.01)
    activity[people // 2] = people - 0.01 * (people - 1) if top is None else top
    return SparseNetwork(("a",), np.zeros(people, int), np.ones((1, people), bool), np.array([[0.49]]), activity=activity)


UNEVEN = {
    "one person has nearly everything": dominated(10_000),
    "one person has far more": dominated(10_000, 1e12),
    "a few are very active": replace(dominated(600), activity=np.random.default_rng(5).pareto(0.5, 600) + 1e-3),
    "gamma": replace(dominated(3000), activity=np.random.default_rng(5).gamma(0.1, 10, 3000)),
    "equal": replace(dominated(600), activity=None),
    "groups": replace(crowded(), present=np.ones((1, 300), bool)),
}


@pytest.mark.parametrize("name", UNEVEN)
def test_work_is_at_most_twice_the_contacts(name):
    """However uneven activity is. Once the first network here took 48 million proposals for 15,000 contacts."""
    network = UNEVEN[name]
    expected = network.expected().sum()
    partners = _FreshContacts(network).partners
    assert sum(group.mean.sum() + group.count.sum() for group in partners) <= 2 * expected * (1 + 1e-9)
    counts = [codes(network, number).size for number in range(10)]
    assert np.mean(counts) == pytest.approx(expected, abs=5 * (expected / 10) ** 0.5)


def test_a_dominant_person_takes_little_memory():
    tracemalloc.start()
    codes(UNEVEN["one person has nearly everything"])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20e6


def test_every_pair_of_a_dominant_person_has_the_right_chance():
    """Pairs are proposed for most people here and listed for one, who has 100,000 times the activity of the least active."""
    activity = np.array([0.01, 0.01, 0.1, 0.5, 1, 1000])
    network = SparseNetwork(("a", "b"), np.array([0, 1, 0, 1, 0, 1]), np.ones((3000, 6), bool), np.array([[0.3, 0.2], [0.2, 0.4]]), activity=activity)
    left, right = np.triu_indices(6, 1)
    found = np.bincount(codes(network) % 36, minlength=36)[left * 6 + right] / 3000
    base = network.probability[network.group[left], network.group[right]]
    odds = base / (1 - base) * activity[left] * activity[right]
    chance = odds / (1 + odds)
    assert np.any(odds > 1)
    assert np.any(odds < 1)
    assert np.all(np.abs(found - chance) < 5 * (chance * (1 - chance) / 3000) ** 0.5 + 2 / 3000)


@pytest.mark.parametrize("kind", [Network, SparseNetwork])
@pytest.mark.parametrize(("dtype", "groups"), [(np.int8, 128), (np.uint8, 256), (np.uint64, 3)])
def test_the_last_group_of_a_small_integer_type_has_its_contacts(kind, dtype, groups):
    """One more than the number of the last group is not a number of its type."""
    names, last = tuple(str(number) for number in range(groups)), np.full(3, groups - 1, dtype)
    network = kind(names, last, np.ones((1, 3), bool), np.ones((groups, groups)))
    assert codes(network).tolist() == [1, 2, 5]
    assert network.expected().sum() == 3


@pytest.mark.parametrize("kind", [Network, SparseNetwork])
@pytest.mark.parametrize("block", [0, -1])
def test_a_block_without_pairs_is_refused(kind, block):
    """It once left out the contacts of some groups and not of others."""
    network = kind(("a", "b"), np.repeat([0, 1], 20), np.ones((1, 40), bool), np.array([[1, 0], [0, 0.05]]))
    with pytest.raises(ValueError, match="block must be at least 1"):
        network.draw(rng.stream(1, 0, "x"), block=block)
