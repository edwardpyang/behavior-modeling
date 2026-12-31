import numpy as np
import pytest

from socialsim.network import DailyEdges
from socialsim.network_metrics import summarize_edges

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
