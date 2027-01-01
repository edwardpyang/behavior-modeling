from dataclasses import fields, replace
from itertools import product

import numpy as np
import pytest

from socialsim import (
    DailyEdges,
    MissingLabel,
    Network,
    NetworkCell,
    NetworkDraw,
    Pipeline,
    Reporting,
    SparseNetwork,
    TargetLabelError,
    rng,
    summarize_edges,
)
from socialsim.network import edge_codes

DAYS, PEOPLE = 4, 24
WORLD = np.random.default_rng(6)
PLAIN = Network(
    ("a", "b", "c"),
    np.repeat([0, 1, 2], [6, 8, 10]),
    np.ones((DAYS, PEOPLE), bool),
    np.array([[0.6, 0.2, 0.3], [0.2, 0.4, 0.1], [0.3, 0.1, 0.5]]),
)
ALL_SEEN = np.ones((DAYS, PEOPLE))
# Two directions of one pair have the same chance, and pairs of groups differ.
BY_GROUP = Pipeline((Reporting(np.array([[0.9, 0.3, 0.6], [0.3, 0.5, 0.8], [0.6, 0.8, 0.2]])),))
BY_GROUP_AND_DAY = Pipeline((*BY_GROUP.stages, Reporting(np.array([1, 0.5, 0.8, 0.6])[:, None, None] * np.ones((3, 3)))))
ACTIVE = {"activity": WORLD.gamma(2, 1, PEOPLE)}
AWAY = {"present": WORLD.random((DAYS, PEOPLE)) < 0.7}
REPEATING = {"persistence": 0.7}
UNEVEN = WORLD.uniform(0.4, 1, (DAYS, PEOPLE))
CELLS = {
    "nothing": NetworkCell(PLAIN, ALL_SEEN),
    "activity": NetworkCell(replace(PLAIN, **ACTIVE), ALL_SEEN),
    "persistence": NetworkCell(replace(PLAIN, **REPEATING), ALL_SEEN),
    "absences": NetworkCell(replace(PLAIN, **AWAY), ALL_SEEN),
    "visibility": NetworkCell(PLAIN, UNEVEN),
    "retention": NetworkCell(PLAIN, ALL_SEEN, BY_GROUP),
    "retention by day": NetworkCell(PLAIN, ALL_SEEN, BY_GROUP_AND_DAY),
    "persistence and absences": NetworkCell(replace(PLAIN, **REPEATING, **AWAY), ALL_SEEN),
    "all": NetworkCell(replace(PLAIN, **ACTIVE, **REPEATING, **AWAY), UNEVEN, BY_GROUP_AND_DAY),
}


def misfit(draws, expected):
    """Return the largest gap between the average draw and what is expected, in simulation errors."""
    draws = np.asarray(draws, float)
    error = draws.std(0, ddof=1) / len(draws) ** 0.5
    assert np.all(expected[error == 0] == pytest.approx(draws.mean(0)[error == 0], abs=0.01))
    return np.abs((draws.mean(0) - expected)[error > 0] / error[error > 0]).max()


def sparse(network):
    """Return the same people and chances, drawn in the other way."""
    settings = {item.name: getattr(network, item.name) for item in fields(network)}
    return SparseNetwork(**settings)


@pytest.mark.parametrize("kind", [Network, SparseNetwork])
@pytest.mark.parametrize("name", CELLS)
def test_draws_match_expected_contacts_and_records(name, kind):
    cell = CELLS[name]
    if kind is SparseNetwork:
        cell = replace(cell, network=sparse(cell.network))
    drawn = [cell.draw(rng.stream(7, number, name)) for number in range(3000)]
    assert misfit(drawn, cell.recorded()) < 5
    assert cell.recorded().sum() > 20
    contacts = [cell.network.draw(rng.stream(7, number, name)) for number in range(1000)]
    assert misfit([np.bincount(edges.day, minlength=DAYS) for edges in contacts], cell.truth().sum((1, 2))) < 5


def one_contact(left, right, people, days=1):
    return DailyEdges(np.array([0]), np.array([left]), np.array([right]), n_days=days, n_people=people)


def test_records_must_cover_the_same_people_and_days():
    # With five and with four people, these two different contacts have the same edge code.
    latent, recorded = one_contact(1, 2, 5), one_contact(1, 3, 4)
    assert edge_codes(latent) == edge_codes(recorded)
    empty = DailyEdges(*[np.zeros(0, int)] * 3, n_days=1, n_people=4)
    longer = DailyEdges(*[np.zeros(0, int)] * 3, n_days=2, n_people=5)
    for other in (recorded, empty, longer):
        with pytest.raises(ValueError, match="same days and people"):
            NetworkDraw(latent, other, np.ones((other.n_days, other.n_people), bool), np.ones(1, bool))


def test_retention_must_be_exactly_the_same_in_both_directions():
    kept = np.ones((3, 3))
    kept[0, 1] -= 1e-12
    with pytest.raises(ValueError, match="both directions"):
        NetworkCell(PLAIN, ALL_SEEN, Pipeline((Reporting(kept),)))


def pair_records(probability, visible, kept):
    """List what one pair's day can look like, as {recorded: chance}, by going through every case."""
    chance = {True: 0.0, False: 0.0}
    for contact, first, second, saved in product((True, False), repeat=4):
        steps = zip((contact, first, second, saved), (probability, *visible, kept), strict=True)
        chance[contact and first and second and saved] += np.prod([part if happened else 1 - part for happened, part in steps])
    return chance


def test_expected_records_match_every_case_by_hand():
    here = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, 1, 1]], bool)
    visibility = np.array([[1, 0.5, 0.2, 0.8], [0.3, 1, 0.6, 0.7], [0, 0.4, 0.9, 0.5]])
    chance, kept = np.array([[0.4, 0.1], [0.1, 0.3]]), np.array([[0.9, 0.5], [0.5, 0.7]])
    group = np.array([0, 0, 1, 1])
    cell = NetworkCell(Network(("a", "b"), group, here, chance), visibility, Pipeline((Reporting(kept),)))
    table = np.zeros((3, 2, 2))
    for day, left, right in product(range(3), range(4), range(4)):
        if left < right and here[day, left] and here[day, right]:
            pair = group[left], group[right]
            found = pair_records(chance[pair], visibility[day, [left, right]], kept[pair])[True] / 2
            table[day][pair] += found
            table[day][pair[::-1]] += found
    assert cell.recorded() == pytest.approx(table)


def test_perfect_records_are_the_contacts():
    draw = NetworkCell(replace(PLAIN, **REPEATING), ALL_SEEN).draw_edges(rng.stream(1, 0, "x"))
    assert np.array_equal(edge_codes(draw.recorded), edge_codes(draw.latent))
    assert draw.visible.all()
    assert draw.valid_day.all()


@pytest.mark.parametrize("pipeline", [Pipeline(), BY_GROUP_AND_DAY])
def test_recording_cannot_change_who_meets(pipeline):
    network = replace(PLAIN, **ACTIVE, **REPEATING, **AWAY)
    latent = edge_codes(network.draw(rng.stream(2, 0, "x")))
    for visibility in (ALL_SEEN, UNEVEN, 0 * ALL_SEEN):
        draw = NetworkCell(network, visibility, pipeline).draw_edges(rng.stream(2, 0, "x"))
        assert np.array_equal(edge_codes(draw.latent), latent)


def test_what_is_drawn_belongs_together():
    cell = CELLS["all"]
    for number in range(50):
        draw = cell.draw_edges(rng.stream(3, number, "x"))
        edges = draw.recorded
        assert not np.any(draw.visible & ~cell.network.present)
        assert np.all(draw.visible[edges.day, edges.left] & draw.visible[edges.day, edges.right])
        assert set(edge_codes(edges)) <= set(edge_codes(draw.latent))


def test_shared_loss_and_separate_loss_have_equal_averages_and_different_records():
    """A center always meets two others, who never meet each other. Either the center or each contact can be lost."""
    star = Network(("center", "other"), np.array([0, 1, 1]), np.ones((1, 3), bool), np.array([[0, 1], [1, 0.0]]))
    shared = NetworkCell(star, np.array([[0.5, 1, 1]]))
    separate = NetworkCell(star, np.ones((1, 3)), Pipeline((Reporting(0.5),)))
    assert shared.recorded() == pytest.approx(separate.recorded())
    assert shared.recorded().sum() == pytest.approx(1)
    for cell, expected in ((shared, [0.5, 0, 0.5]), (separate, [0.25, 0.5, 0.25])):
        found = [len(cell.draw_edges(rng.stream(4, number, "x")).recorded.day) for number in range(4000)]
        share = np.bincount(found, minlength=3) / 4000
        assert np.abs(share - expected).max() < 5 * (0.25 / 4000) ** 0.5
        assert expected[1] or not share[1]


def test_an_outage_is_not_a_day_without_contacts():
    quiet = np.array([[0, 0], [0, 0.0]])
    present = np.ones((3, 4), bool)
    present[2] = False  # Nobody was meant to be there on the last day.
    visibility = np.array([[1.0] * 4, [0] * 4, [1] * 4])
    draw = NetworkCell(Network(("a", "b"), np.array([0, 0, 1, 1]), present, quiet), visibility).draw_edges(rng.stream(5, 0, "x"))
    assert draw.valid_day.tolist() == [True, False, True]
    assert not len(draw.recorded.day)


@pytest.mark.parametrize("persistence", [0.0, 0.5])
def test_records_of_return_visits(persistence):
    """With chance 0.5 and half of the contacts lost, 0.375 of recorded pairs return in the records and 0.75 in truth."""
    crowd = Network(("a",), np.zeros(40, int), np.ones((2, 40), bool), np.array([[0.5]]), persistence)
    cell = NetworkCell(crowd, np.ones((2, 40)), Pipeline((Reporting(0.5),)))
    counts = np.zeros((2, 2))
    for number in range(200):
        draw = cell.draw_edges(rng.stream(6, number, "x"))
        for row, edges in enumerate((draw.latent, draw.recorded)):
            found = summarize_edges(edges, crowd.group, crowd.present, draw.visible, draw.valid_day)
            counts[row] += found["returned"][0], found["prior"][0]
    again = persistence + (1 - persistence) * 0.5
    for (returned, prior), expected in zip(counts, (again, again / 2), strict=True):
        assert returned / prior == pytest.approx(expected, abs=5 * (expected * (1 - expected) / prior) ** 0.5)


@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        (Pipeline((Reporting(np.array([[1, 0.5, 1], [1, 1, 1], [1, 1, 1]])),)), "both directions"),
        (Pipeline((TargetLabelError(0.8 * np.eye(3) + 0.2 / 3),)), "labels alone"),
        (Pipeline((MissingLabel(actor=0.1, target=0.1),)), "labels alone"),
        (Pipeline((Reporting(np.ones((5, 3, 3))),)), "5 strata"),
    ],
)
def test_pipelines_that_a_contact_cannot_go_through_are_refused(pipeline, message):
    with pytest.raises(ValueError, match=message):
        NetworkCell(PLAIN, ALL_SEEN, pipeline)


def test_pipelines_that_change_nothing_are_accepted():
    harmless = Pipeline((TargetLabelError(np.eye(3)), MissingLabel()))
    assert np.array_equal(NetworkCell(PLAIN, ALL_SEEN, harmless).recorded(), PLAIN.expected())


@pytest.mark.parametrize("visibility", [ALL_SEEN[:, :-1], 1.1 * ALL_SEEN, -ALL_SEEN, np.nan * ALL_SEEN, np.ones(PEOPLE)])
def test_impossible_visibility_is_refused(visibility):
    with pytest.raises(ValueError, match="visibility"):
        NetworkCell(PLAIN, visibility)


def test_records_without_a_contact_or_a_witness_are_refused():
    def edges(right):
        return DailyEdges(np.array([0]), np.array([0]), np.array([right]), n_days=1, n_people=3)

    seen, valid = np.array([[True, True, False]]), np.array([True])
    NetworkDraw(edges(1), edges(1), seen, valid)
    for latent, recorded, day in ((edges(2), edges(1), valid), (edges(2), edges(2), valid), (edges(1), edges(1), np.array([True, True]))):
        with pytest.raises(ValueError):
            NetworkDraw(latent, recorded, seen, day)
