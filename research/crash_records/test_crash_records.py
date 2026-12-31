import json

import numpy as np
import pytest
from crash_records import (
    ALL,
    CYCLISTS,
    NO_COLLISION,
    VERSUS_CAR_OCCUPANTS,
    VERSUS_MOTORCYCLISTS,
    admissions,
    direction,
    main,
    recording,
    share_without_collision,
    study,
    table,
    weighted_by_user,
)

from socialsim import OddsRatio, complete_cases, mantel_haenszel, ratio_by_stage, recording_ratio_to_explain


def test_figures_match_the_published_percentages():
    percent = {
        "cyclist": (16, 19, 3),
        "motorcyclist": (39, 44, 25),
        "car occupant": (49, 51, 48),
    }
    for user, (female, male, none) in percent.items():
        shown = [100 * part.matched / part.total for part in (*ALL[user], NO_COLLISION[user])]
        assert shown == pytest.approx([female, male, none], abs=0.51)
    assert (table("matched") < table("total")).all()
    assert (table("matched") > 0).all()


def test_the_world_and_its_records_are_the_published_counts():
    truth = admissions().expected()
    assert truth[0] == pytest.approx(table("total"))
    records = complete_cases(recording()["by both together"].expected(truth))
    assert records[0] == pytest.approx(table("matched"))


def test_police_records_reverse_the_comparison():
    for question, hospital, police in ((VERSUS_MOTORCYCLISTS, 3.24, 0.45), (VERSUS_CAR_OCCUPANTS, 11.2, 0.80)):
        first, last = ratio_by_stage(admissions(), recording()["by both together"], question)
        assert first[1] == pytest.approx(hospital, abs=0.01)
        assert last[1] == pytest.approx(police, abs=0.01)


def test_recording_that_depends_on_one_side_would_do_no_harm():
    for name in ("by road user only", "by crash only"):
        first, last = ratio_by_stage(admissions(), recording()[name], VERSUS_MOTORCYCLISTS)
        assert last[1] == pytest.approx(first[1])


def test_pooling_road_users_lets_recording_by_road_user_move_the_ratio():
    pooled = OddsRatio("no collision", "cyclist")
    first, last = ratio_by_stage(admissions(), recording()["by road user only"], pooled)
    assert (first[1], last[1]) == pytest.approx((6.60, 6.88), abs=0.005)
    first, last = ratio_by_stage(admissions(), recording()["by crash only"], pooled)
    assert last[1] == pytest.approx(first[1])


def test_a_share_is_changed_by_errors_that_cancel_from_the_odds_ratio():
    shares = {name: ratio_by_stage(admissions(), pipeline, CYCLISTS) for name, pipeline in recording().items()}
    true_share, by_user = (value for _, value in shares["by road user only"])
    assert true_share == pytest.approx(share_without_collision(table("total"))[0])
    assert by_user == pytest.approx(true_share)
    rates = table("matched").sum(1) / table("total").sum(1)
    odds = true_share / (1 - true_share) * rates[0] / rates[1]
    assert shares["by crash only"][-1][1] == pytest.approx(odds / (1 + odds))
    assert shares["by both together"][-1][1] == pytest.approx(share_without_collision(table("matched"))[0])


def test_weighting_by_road_user_restores_totals_and_nothing_else():
    matched, total = table("matched"), table("total")
    weighted = weighted_by_user(matched)
    assert weighted.sum(0) == pytest.approx(total.sum(0))
    assert share_without_collision(weighted) == pytest.approx(share_without_collision(matched))
    assert share_without_collision(total)[0] > 0.6 > 0.1 > share_without_collision(weighted)[0]


def test_the_gap_between_sources_is_the_recording_ratio():
    truth, records = (VERSUS_MOTORCYCLISTS.tables(table(name)[None], admissions().groups) for name in ("total", "matched"))
    rates = table("matched") / table("total")
    ratio = (rates[0, 0] / rates[1, 0]) / (rates[0, 1] / rates[1, 1])
    tips = [recording_ratio_to_explain(mantel_haenszel(counts)).ratio for counts in (records, truth)]
    assert tips[0] / tips[1] == pytest.approx(ratio)
    assert 1 / ratio == pytest.approx(7.2, abs=0.1)


def test_one_region_reaches_the_wrong_conclusion_more_often_than_not():
    results = study(300, seed=2).run()
    hospital = direction(results.estimates["every admission", "cyclist vs motorcyclist"])
    police = direction(results.estimates["police records", "cyclist vs motorcyclist"])
    assert hospital == (0, 1)
    assert police[0] > 0.55
    assert police[1] < 0.01


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    saved = json.loads(path.read_text())
    assert len(saved["summary"]) == 6
    assert np.isfinite(list(saved["ratios"]["vs motorcyclists"].values())).all()
    assert "police" in capsys.readouterr().out
