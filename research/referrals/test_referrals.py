import json

import numpy as np
import pytest
from referrals import (
    RECORDED_GAP,
    SAME_DOCTOR,
    SAME_PRACTICE,
    VISITS,
    audit,
    clinic,
    entry,
    main,
    recorded_ratio,
    scenarios,
    unequal_care,
)

LOOK_ALIKE = ("doctors refer Y less", "Y's referrals go unrecorded", "Y sees doctors who refer less")


@pytest.fixture(scope="module")
def built():
    return scenarios()


def truth(cell, question):
    return question.value(cell.world.expected(), cell.world.groups)


def test_every_world_has_the_same_visits(built):
    for cell in built[0].values():
        assert cell.world.expected().sum() == pytest.approx(VISITS)
    assert np.allclose(unequal_care(0.5).expected().sum(1), clinic().expected().sum(1))


def test_three_reasons_look_the_same_within_practices(built):
    for name in LOOK_ALIKE:
        assert recorded_ratio(built[0][name], SAME_PRACTICE) == pytest.approx(RECORDED_GAP)


def test_only_one_of_them_is_unequal_care(built):
    cells, settings = built
    true = [truth(cells[name], SAME_DOCTOR) for name in LOOK_ALIKE]
    assert true == pytest.approx([settings["true_ratio"], 1, 1])
    assert settings["true_ratio"] < 0.8


def test_comparing_within_doctors_exposes_sorting_but_not_missing_entries(built):
    care, records, sorting = (recorded_ratio(built[0][name], SAME_DOCTOR) for name in LOOK_ALIKE)
    assert sorting == pytest.approx(1)
    assert records == pytest.approx(care, abs=0.02)


def test_records_can_hide_a_real_gap(built):
    cell = built[0]["real gap, hidden by records"]
    assert truth(cell, SAME_DOCTOR) < 0.8
    assert recorded_ratio(cell, SAME_PRACTICE) == pytest.approx(1)


def test_missing_entries_become_not_referred_and_no_visit_is_lost():
    kernel = entry("Y", 0.8).kernel(2, 3)[0]
    assert np.allclose(kernel.sum((2, 3)), 1)
    assert kernel[0, 1, 1, 1] == pytest.approx(0.2)
    assert kernel[0, 0, 0, 0] == kernel[1, 1, 1, 1] == 1


def test_audit_matches_a_direct_count():
    share, charts = audit(0.8)
    referred, not_referred, _ = entry("Y", 0.8).expected(clinic().expected()).sum(0)[:, 1]
    lost = clinic().expected().sum(0)[0, 1] - referred
    assert share == pytest.approx(lost / not_referred)
    assert 1 - (1 - share) ** charts >= 0.95 > 1 - (1 - share) ** (charts - 1)


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    saved = json.loads(path.read_text())
    assert len(saved["summary"]) == 10
    assert saved["manifest"]["schema"] == 2
    assert "same practice" in capsys.readouterr().out
