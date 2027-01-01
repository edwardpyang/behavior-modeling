import pickle
import subprocess
import sys

import numpy as np
import pytest

from socialsim import (
    Analysis,
    Cell,
    DailyEdges,
    Experiment,
    Fractions,
    Groups,
    Network,
    NetworkCell,
    OddsRatio,
    Pipeline,
    Rate,
    Reporting,
    SameGroupShare,
    Scale,
    World,
    rng,
    standardized,
    summarize_edges,
)
from socialsim.network_metrics import pooled_share

GROUP = np.array([0, 0, 1, 1])
SEEN = np.ones((3, 4), bool)
VALID = np.ones(3, bool)


def edges(*rows, days=3):
    table = np.array(sorted(rows), int).reshape(-1, 3)
    return DailyEdges(*table.T, n_days=days, n_people=4)


def lists(found):
    return {name: [None if np.isnan(value) else value for value in values.ravel().tolist()] for name, values in found.items()}


def without(*places):
    seen = SEEN.copy()
    for place in places:
        seen[place] = False
    return seen


def test_summary_by_hand():
    found = lists(summarize_edges(edges((0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 2, 3), (2, 0, 3)), GROUP, SEEN, SEEN, VALID))
    assert found["degree"] == [2, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1]
    assert found["contacts"] == [2, 2, 1]
    assert found["same_group_share"] == [0.5, 1, 0]
    assert found["prior"] == [2, 2]
    assert found["returned"] == [1, 0]
    assert found["repeat_share"] == [0.5, 0]


def test_a_pair_that_was_seen_and_did_not_meet_differs_from_one_that_was_not_seen():
    yesterday = edges((0, 0, 1))
    seen = lists(summarize_edges(yesterday, GROUP, SEEN, SEEN, VALID))
    assert (seen["returned"][0], seen["prior"][0], seen["repeat_share"][0]) == (0, 1, 0)
    for present, visible in ((SEEN, without((1, 1))), (without((1, 1)), SEEN)):
        gone = lists(summarize_edges(yesterday, GROUP, present, visible, VALID))
        assert (gone["returned"][0], gone["prior"][0], gone["repeat_share"][0]) == (0, 0, None)
        assert gone["degree"][4:8] == [0, None, 0, 0]


def test_an_outage_differs_from_a_day_without_contacts():
    contacts = edges((0, 0, 1), (2, 0, 1))
    quiet = lists(summarize_edges(contacts, GROUP, SEEN, SEEN, VALID))
    assert quiet["contacts"] == [1, 0, 1]
    assert quiet["same_group_share"] == [1, None, 1]
    assert quiet["degree"][4:8] == [0] * 4
    assert quiet["prior"] == [1, 0]
    assert quiet["repeat_share"] == [0, None]
    outage = lists(summarize_edges(contacts, GROUP, SEEN, without(1), np.array([True, False, True])))
    assert outage["contacts"] == [1, None, 1]
    assert outage["degree"][4:8] == [None] * 4
    # Nothing is compared across the gap, although the same pair met on both sides of it.
    assert outage["prior"] == outage["returned"] == outage["repeat_share"] == [None, None]


def test_one_day_and_no_contacts():
    found = summarize_edges(edges(days=1), GROUP, SEEN[:1], SEEN[:1], VALID[:1])
    assert found["contacts"].tolist() == [0]
    assert found["prior"].shape == found["repeat_share"].shape == (0,)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"visible": without((0, 1))}, "absent or not visible"),
        ({"present": without((0, 1))}, "absent or not visible"),
        ({"visible": SEEN.astype(float)}, "True or False"),
        ({"valid_day": np.ones(3)}, "True or False"),
        ({"valid_day": np.ones(2, bool)}, "must cover"),
        ({"group": GROUP[:3]}, "must cover"),
        ({"present": SEEN[:2], "visible": SEEN[:2]}, "cover"),
    ],
)
def test_summaries_need_known_and_matching_schedules(changed, message):
    given = {"group": GROUP, "present": SEEN, "visible": SEEN, "valid_day": VALID} | changed
    with pytest.raises(ValueError, match=message):
        summarize_edges(edges((0, 0, 1)), **given)


SIDES = Groups(("a", "b"), ("a", "b"))
COUNTS = np.array([[[3, 1], [1, 5]], [[0, 0.5], [0.5, 1]]])
QUESTION = SameGroupShare()


def small_cell(**changes):
    """Six people in two groups on two days, who rarely meet."""
    network = Network(("a", "b"), np.array([0, 0, 0, 1, 1, 1]), np.ones((2, 6), bool), np.array([[0.2, 0.05], [0.05, 0.2]]), **changes)
    return NetworkCell(network, np.ones((2, 6)), Pipeline((Reporting(np.array([[0.5, 1], [1, 0.5]])),)))


def test_the_share_pools_days_by_their_contacts():
    # 8 of 10 contacts, then 1 of 2. The average of the days would be 0.65.
    assert QUESTION.value(COUNTS, SIDES) == pytest.approx(9 / 12)
    found = QUESTION.estimator(QUESTION.tables(COUNTS, SIDES))
    assert found.value == pytest.approx(9 / 12)
    assert found.scale == QUESTION.scale == Scale.LOGIT
    assert np.isnan([found.se, found.p]).all()


def test_halves_are_not_counted_as_contacts():
    """Twelve contacts give the error of twelve, not of the entries that they are split over."""
    fractions = QUESTION.tables(COUNTS, SIDES)
    assert fractions.out_of.item() == 12
    assert standardized(fractions).se == pytest.approx((12 * 0.75 * 0.25) ** -0.5)


@pytest.mark.parametrize(("counts", "share"), [(np.zeros((1, 2, 2)), np.nan), (np.eye(2)[None], 1), (1 - np.eye(2)[None], 0)])
def test_the_ends_have_a_share_and_no_estimate(counts, share):
    assert QUESTION.value(counts, SIDES) == pytest.approx(share, nan_ok=True)
    assert np.isnan(pooled_share(QUESTION.tables(counts, SIDES)).point)


def test_the_share_needs_the_same_groups_on_both_sides():
    with pytest.raises(TypeError, match="same groups"):
        QUESTION.value(COUNTS, Groups(("a", "b"), ("b", "a")))
    with pytest.raises(TypeError, match="same groups"):
        QUESTION.value(COUNTS[0], SIDES)


def test_the_estimator_needs_one_share():
    rate = Rate("a", np.array([5.0, 5.0]))
    for wrong in (rate.tables(COUNTS, SIDES), Fractions(np.ones((1, 2)), np.ones((1, 2)), np.ones(1), True)):
        with pytest.raises(TypeError, match="one share"):
            pooled_share(wrong)
    with pytest.raises(TypeError, match="one share"):
        Analysis(OddsRatio("a", "b"), pooled_share).estimate(COUNTS, SIDES)


def test_the_runner_scores_a_network():
    cell = small_cell(persistence=0.5)
    analyses = {"share": Analysis(QUESTION), "naive": Analysis(QUESTION, standardized)}
    results = Experiment({"small": cell}, analyses, 600, seed=1).run()
    share, naive = results.summary()
    assert share.measure == "same-group share"
    assert share.truth == pytest.approx(1.2 / 1.65)
    assert share.recorded == pytest.approx(0.6 / 1.05)
    # Many draws hold no contact, or only one kind. They are counted, and the rest have no error and no p-value.
    assert share.failed == naive.failed > 200
    assert share.no_error == 600 - share.failed
    assert np.isnan(share.coverage)
    assert np.isnan(share.rejection)
    assert np.isnan(naive.rejection)
    assert 0 < naive.coverage < 1
    assert np.array_equal(results.estimates["small", "share"][:, 0], results.estimates["small", "naive"][:, 0], equal_nan=True)


def test_the_share_works_for_events_between_groups_too():
    world = World.create(["a", "b"], 10, [0.5, 0.5], [0.5, 0.5], affinity=np.array([[3, 1], [1, 3]]))
    cell = Cell(world)
    assert QUESTION.value(cell.truth(), cell.groups) == pytest.approx(0.75)


def test_results_depend_on_neither_workers_nor_other_cells():
    here = np.random.default_rng(1).random((2, 6)) < 0.9
    cells = {"even": small_cell(), "uneven": NetworkCell(Network(**vars(small_cell().network) | {"present": here}), 0.8 * here)}
    analyses = {"naive": Analysis(QUESTION, standardized)}
    one, *others = (Experiment(cells, analyses, 24, seed=2).run(workers) for workers in (1, 2, 3))
    assert all(one.truth == other.truth for other in others)
    alone = Experiment({"uneven": cells["uneven"]}, analyses, 24, seed=2).run()
    for key, estimates in one.estimates.items():
        assert all(np.array_equal(estimates, other.estimates[key], equal_nan=True) for other in others)
    assert np.array_equal(alone.estimates["uneven", "naive"], one.estimates["uneven", "naive"], equal_nan=True)
    assert np.isfinite(one.estimates["uneven", "naive"]).any()


def test_a_copy_sent_to_another_process_draws_the_same():
    cell = small_cell(persistence=0.5, activity=np.arange(1.0, 7))
    copy = pickle.loads(pickle.dumps(cell))
    assert np.array_equal(copy.recorded(), cell.recorded())
    assert np.array_equal(copy.draw(rng.stream(3, 0, "draw")), cell.draw(rng.stream(3, 0, "draw")))
    draw = cell.draw_edges(rng.stream(3, 0, "draw"))
    assert np.array_equal(pickle.loads(pickle.dumps(draw)).recorded.left, draw.recorded.left)


def test_the_manifest_records_the_weights_and_the_schedule():
    def manifest(**changes):
        return Experiment({"x": small_cell(**changes)}, {"share": Analysis(QUESTION)}).manifest()

    weights = np.arange(1.0, 7)
    config = manifest(activity=weights)["config"]
    network = config["cells"]["x"]["network"]
    assert network["activity"] == weights.tolist()
    assert network["present"] == [[True] * 6] * 2
    assert config["analyses"]["share"]["estimator"] == "socialsim.network_metrics.pooled_share"
    assert manifest()["config_sha256"] != manifest(activity=weights)["config_sha256"]


@pytest.mark.parametrize("module", ["network", "network_observation", "network_metrics"])
def test_each_module_can_be_imported_first(module):
    subprocess.run([sys.executable, "-c", f"import socialsim.{module}"], check=True)
