import json

import numpy as np
import pytest
import statsmodels.api as sm
from referrals import (
    RECORDED_GAP,
    SAME_DOCTOR,
    SAME_PRACTICE,
    VISITS,
    audit,
    best_fit,
    clinic,
    entry,
    main,
    recorded_ratio,
    same_records,
    scenarios,
    told_apart,
    unequal_care,
    visits_to_tell_apart,
)

from socialsim import Cell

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


def test_one_entry_rate_nearly_gives_the_records_of_unequal_care(built):
    care, records, _ = (built[0][name] for name in LOOK_ALIKE)
    ratios = [recorded_ratio(cell, SAME_DOCTOR) for cell in (care, records)]
    assert ratios == pytest.approx([0.7259, 0.7288], abs=5e-5)
    assert np.abs(care.recorded() - records.recorded()).max() > 1


@pytest.mark.parametrize("ratio", [0.3, 0.7259, 1])
def test_entry_rates_that_vary_by_doctor_can_give_exactly_the_records_of_unequal_care(ratio):
    twin, care = same_records(ratio), Cell(unequal_care(ratio))
    kernel = twin.pipeline.kernel(2, 3)
    assert ((kernel >= 0) & (kernel <= 1)).all()
    assert np.allclose(kernel.sum((-2, -1)), 1)
    assert twin.pipeline.expected(twin.truth()) == pytest.approx(care.pipeline.expected(care.truth()), abs=1e-10)
    assert (truth(twin, SAME_DOCTOR), truth(care, SAME_DOCTOR)) == pytest.approx((1, ratio))


def test_missing_entries_cannot_raise_a_ratio():
    with pytest.raises(ValueError, match="only lower"):
        same_records(1.1)


def test_fits_match_a_logistic_model_and_a_search(built):
    care, records, _ = (built[0][name] for name in LOOK_ALIKE)
    counts = np.random.default_rng(3).poisson(3 * care.recorded()[:12]).astype(float)
    rows = np.stack([np.delete(counts, 1, 2).sum(2), counts[:, :, 1]], 1).reshape(-1, 2)
    design = np.c_[np.repeat(np.eye(12), 2, axis=0), np.tile([0, 1], 12)]
    model = sm.GLM(rows, design, family=sm.families.Binomial()).fit(tol=1e-12)
    likelihood, ratio = best_fit(counts, entries=False)
    chance = model.predict(design)
    assert ratio == pytest.approx(np.exp(model.params[-1]), rel=1e-5)
    assert likelihood == pytest.approx((rows[:, 0] * np.log(chance) + rows[:, 1] * np.log(1 - chance)).sum())

    # With the expected records of one entry rate, that explanation fits perfectly and gives the rate back.
    likelihood, rate = best_fit(records.recorded(), entries=True)
    assert rate == pytest.approx(built[1]["entry_rate_y"], rel=1e-5)
    pooled = np.stack([np.delete(records.recorded(), 1, 2).sum(2), records.recorded()[:, :, 1]], 1)
    assert likelihood == pytest.approx((pooled * np.log(pooled / pooled.sum(2, keepdims=True))).sum())


def test_more_visits_tell_two_uniform_explanations_apart():
    visits = visits_to_tell_apart()
    assert visits == pytest.approx(30_600, rel=0.01)
    # The large-sample figure is 95%. With 320 doctors' rates to estimate, simulation gives one or two points less.
    assert all(0.90 < share < 0.98 for share in told_apart(visits, 400, seed=2).values())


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
    assert len(saved["telling_apart"]) == 2
    assert "same practice" in capsys.readouterr().out
