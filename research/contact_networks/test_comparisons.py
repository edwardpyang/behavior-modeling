from dataclasses import replace
from itertools import combinations

import comparisons
import numpy as np
import pytest
from comparisons import (
    BETWEEN,
    PERSISTENCE,
    WITHIN,
    NewPeople,
    activity_cells,
    compare,
    describe_people,
    engine_cells,
    even_network,
    loss_cells,
    main,
    match_average,
    match_totals,
    networks,
    pooled_ratio,
    uneven_activity,
    with_same_totals,
)

from socialsim import AgentEngine, Cell, Network, Pipeline, Reporting, SameGroupShare
from socialsim.rng import stream

# 20 people in each of four groups, by hand.
TRUE_SHARE = 4 * 190 * WITHIN / (4 * 190 * WITHIN + 6 * 400 * BETWEEN)


def test_uneven_activity_has_the_right_mean_and_spread():
    weights = uneven_activity(200_000, 0.5, stream(1, 0, "activity"))
    assert weights.mean() == pytest.approx(1, abs=0.02)
    assert weights.var() == pytest.approx(2, rel=0.05)
    assert uneven_activity(10_000, 0.001, stream(1, 0, "activity")).min() > 0


def test_totals_are_matched_and_the_rest_is_reported():
    group = np.array([0] * 12 + [1] * 9 + [2])
    chance = np.array([[0.2, 0, 0.3], [0, 1, 0.05], [0.3, 0.05, 0.4]])
    network = Network(("a", "b", "c"), group, np.ones((2, 22), bool), chance)
    weights = uneven_activity(22, 0.5, stream(2, 0, "activity"))
    matched, unmatched = match_totals(network, weights)
    assert unmatched == [("c", "c")]
    assert matched.probability[0, 1] == 0
    assert matched.probability[1, 1] == 1
    total = np.zeros((3, 3))
    for left, right in combinations(range(22), 2):
        odds = np.float64(matched.probability[group[left], group[right]])
        odds = odds / (1 - odds) * weights[left] * weights[right] if odds < 1 else 1e300
        total[group[left], group[right]] += odds / (1 + odds)
    assert total == pytest.approx(np.array([[66 * 0.2, 0, 12 * 0.3], [0, 36, 9 * 0.05], [0, 0, 0]]))


def test_people_who_come_and_go_are_not_matched():
    here = np.ones((2, 4), bool)
    here[1, 0] = False
    with pytest.raises(ValueError, match="always present"):
        match_totals(Network(("a",), np.zeros(4, int), here, np.array([[0.5]])), np.ones(4))


def test_the_average_over_new_people_matches_random_people():
    chance = np.array([WITHIN, BETWEEN, 0.0, 1.0])
    baseline = match_average(chance, 0.5)
    one, other = (uneven_activity(400_000, 0.5, stream(3, 0, "activity", side)) for side in ("one", "other"))
    odds = (baseline[:2] / (1 - baseline[:2]))[:, None] * one * other
    drawn = odds / (1 + odds)
    assert np.all(np.abs(drawn.mean(1) - chance[:2]) < 5 * drawn.std(1) / 400_000**0.5)
    assert baseline[2:].tolist() == [0, 1]


@pytest.mark.parametrize("rematched", [False, True])
def test_new_people_keep_the_expected_contacts(rematched):
    cell = NewPeople(even_network(per_group=5), rematched=rematched)
    drawn = np.array([cell.draw(stream(4, number, "draw")).sum(0) for number in range(400)])
    error = drawn.std(0, ddof=1) / 400**0.5
    assert np.all(np.abs(drawn.mean(0) - cell.truth().sum(0)) < 5 * error)


def test_every_model_has_the_same_expected_records():
    networks_ = networks()
    assert len(networks_) == 4
    for network in networks_.values():
        world = with_same_totals(network)
        assert world.expected() == pytest.approx(network.expected())
        assert network.expected() == pytest.approx(even_network().expected())
    for pipeline, kept in ((Pipeline(), 1), (Pipeline((Reporting(0.8),)), 0.8)):
        cells = engine_cells(pipeline)
        assert len(cells) == 13
        for cell in cells.values():
            assert cell.recorded() == pytest.approx(kept * even_network().expected())
            assert SameGroupShare().value(cell.recorded(), cell.groups) == pytest.approx(TRUE_SHARE)


def test_engines_repeat_the_side_that_their_name_says():
    engines = {
        name: cell.engine for name, cell in engine_cells(Pipeline()).items() if isinstance(cell, Cell) and isinstance(cell.engine, AgentEngine)
    }
    assert len(engines) == 8
    for name, engine in engines.items():
        assert name.startswith(f"repeat {engine.persistent}s")
        assert name.endswith(f"habit {engine.habit}")
        assert ("uneven" in name) == (engine.concentration < 1)


def test_uneven_activity_misleads_only_when_the_people_are_new():
    cells = {name: cell for name, cell in activity_cells().items() if "matched" not in name}
    even, frozen, new, repeating, both = compare(cells, 300, 1)
    assert even.excluded < 0.10
    assert frozen.excluded < 0.10
    assert frozen.spread < even.spread + 0.05
    assert new.excluded > 0.25
    assert new.spread > 1.7
    assert repeating.excluded > 0.18
    assert both.excluded > 0.12


def test_habits_and_persistence_mislead_over_all_days_and_persistence_not_on_one():
    names = (
        "independent events",
        "repeat actors, uneven, habit 0.0",
        "repeat actors, uneven, habit 0.8",
        f"network, even, persistence {PERSISTENCE}",
    )
    cells = {name: cell for name, cell in engine_cells(Pipeline()).items() if name in names}
    rows = {(row.cell, row.analysis): row.excluded for row in compare(cells, 300, 1, last_day=True)}
    assert max(rows[name, day] for name in names[:2] for day in ("all", "last")) < 0.10
    assert rows[names[2], "all"] > 0.5
    assert rows[names[3], "all"] > 0.18 > 2 * rows[names[3], "last"]


def test_loss_moves_the_share_only_when_it_is_unequal():
    cells = loss_cells()
    shares = {name: SameGroupShare().value(cell.recorded(), cell.groups) for name, cell in cells.items()}
    equal = [name for name in cells if name.split()[0] in ("complete", "each", "three")]
    assert len(equal) == 4
    assert [shares[name] for name in equal] == pytest.approx([TRUE_SHARE] * 4)
    # Seeing one group on 40% of days leaves 0.16 of its own contacts and 0.4 of those with others.
    within, between = 190 * WITHIN * (3 + 0.16), 400 * BETWEEN * (3 + 3 * 0.4)
    assert shares["group A seen with chance 0.4"] == pytest.approx(within / (within + between))
    lost = shares["half of contacts within groups lost"]
    assert lost / (1 - lost) == pytest.approx(0.5 * TRUE_SHARE / (1 - TRUE_SHARE))


def test_bias_is_divided_into_recording_and_the_rest_and_failures_are_counted():
    chosen = ("half of contacts within groups lost", "12 people, each person seen with chance 0.4")
    lost, _, few, last = compare({name: loss_cells()[name] for name in chosen}, 200, 1, last_day=True)
    assert lost.bias_recorded == pytest.approx(np.log(0.5))
    assert abs(lost.bias - lost.bias_recorded) < 5 * lost.bias_mcse
    assert last.failed > few.failed > 0
    assert all(row.usable + row.failed == 200 for row in (lost, few, last))


def test_only_networks_describe_people_and_pairs():
    found = {name: describe_people(network, 60) for name, network in networks().items()}
    for row in found.values():
        assert row.degree == pytest.approx(19 * WITHIN + 60 * BETWEEN, rel=0.03)
        assert abs(row.repeat_share - row.repeat_expected) < 5 * row.repeat_mcse
    even, repeating, uneven, _ = found.values()
    assert uneven.degree_spread > 5 * even.degree_spread
    # Uneven activity alone makes the same pairs meet again.
    assert 2 * even.repeat_share < uneven.repeat_share < repeating.repeat_share


def test_renaming_people_leaves_the_comparison_alone():
    network = networks()[f"network, uneven, persistence {PERSISTENCE}"]
    order = np.random.default_rng(5).permutation(network.group.size)
    assert network.activity is not None
    moved = replace(network, group=network.group[order], activity=network.activity[order])
    one, other = compare({name: comparisons.everyone_seen(world) for name, world in (("one", network), ("other", moved))}, 300, 1)
    assert other.truth == pytest.approx(one.truth)
    assert abs(one.bias - other.bias) < 5 * np.hypot(one.bias_mcse, other.bias_mcse)
    assert other.spread == pytest.approx(one.spread, rel=5 / 300**0.5)


def test_command_line_output(capsys):
    main(["--repetitions", "3"])
    shown = capsys.readouterr().out
    assert shown.count("spread/error") == 4
    assert "meet again" in shown


def test_return_visits_pool_contacts_over_draws():
    """Two people of A always meet, and each meets the person of B half of the time."""
    chance = np.array([[1, 0.5], [0.5, 0]])
    found = describe_people(Network(("A", "B"), np.array([0, 0, 1]), np.ones((2, 3), bool), chance), 4000)
    # Expected returns are 1 + 1/4 + 1/4, from 1 + 1/2 + 1/2 contacts. The average share in one draw would be 19/24.
    assert found.repeat_expected == pytest.approx(0.75)
    assert abs(found.repeat_share - 0.75) < 5 * found.repeat_mcse < 0.03
    assert found.empty == 0


def test_draws_without_contacts_are_counted_and_do_not_spoil_the_rest():
    pair = Network(("A",), np.array([0, 0]), np.ones((2, 2), bool), np.array([[0.3]]))
    found = describe_people(pair, 2000)
    assert found.empty == pytest.approx(1400, abs=100)
    assert abs(found.repeat_share - 0.3) < 5 * found.repeat_mcse
    never = describe_people(replace(pair, probability=np.array([[0.0]])), 10)
    assert np.isnan(never.repeat_share)
    assert never.empty == 10


def test_error_of_a_pooled_ratio():
    generator = np.random.default_rng(1)
    whole = generator.poisson(5, (4000, 50))
    ratios = [pooled_ratio(generator.binomial(row, 0.3), row) for row in whole]
    values, errors = np.array(ratios).T
    assert values.std() == pytest.approx(errors.mean(), rel=0.1)
