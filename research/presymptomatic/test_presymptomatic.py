import numpy as np
import pytest
from presymptomatic import (
    ERRORS,
    LIKE_GUANGDONG,
    METHODS,
    Study,
    changing,
    draw_dates,
    early_and_late,
    error_table,
    fit_times,
    follow,
    interval_by_group,
    made_up_outbreak,
    main,
    on_the_day,
    read_pairs,
    truth_behind,
    without_repeats,
)

HEADER = "incubation,latent,serial,serial_infector,infector,onset_infectee1,expol1,expou1,shedl1,shedu1,onset_infector1,serial1"
# Made-up rows. The second is not a pair, and the last two have the same dates.
ROWS = ["1,1,1,1,1,107,101,103,0,0,102,5", "1,1,2,,1,,101,103,0,0,102,", "1,1,1,1,1,110,104,104,0,0,104,6", "1,1,1,1,1,110,104,104,0,0,104,6"]


@pytest.fixture(scope="module")
def outbreak():
    return made_up_outbreak(3)


def test_reading_the_published_layout(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("\n".join([HEADER, *ROWS]))
    study = read_pairs(path)
    assert study.dates.tolist() == [[-1, 1, 5], [0, 0, 6], [0, 0, 6]]
    assert study.ill.tolist() == [0, 2, 2]
    assert study.events().tolist() == [0, 1, 1]
    assert study.seen_by(7).tolist() == [True, False, False]
    assert without_repeats(study).count.sum() == 2


def test_errors_move_the_answer_as_reported():
    table = error_table(LIKE_GUANGDONG)
    truth = LIKE_GUANGDONG.share_before
    assert table["nothing"]["joint fit"] == pytest.approx(truth, abs=1e-3)
    assert table["traced from 2 days before"]["joint fit"] < truth - 0.15
    assert table["outbreak growing 20% a day"]["joint fit"] > truth + 0.08
    assert all(abs(row["joint fit"] - truth) < 0.03 for name, row in table.items() if "reversed" in name)
    for row in table.values():
        assert row["start"] > row["middle"] > row["end"]
    assert set(table) == set(ERRORS)
    assert set(METHODS) < set(table["nothing"])


def test_truth_behind_a_fit_gives_that_fit_back():
    dates = ERRORS["infector's day misremembered by 1 (sd)"]
    behind = truth_behind(LIKE_GUANGDONG, dates)
    assert behind is not None
    # Errors in the zero of the clock add their variance to the spread of times and leave the means alone.
    assert behind.sd == pytest.approx((LIKE_GUANGDONG.sd**2 - 1) ** 0.5, abs=0.03)
    assert behind.mean == pytest.approx(LIKE_GUANGDONG.mean, abs=0.01)
    assert behind.incubation_mean == pytest.approx(5.8, abs=0.02)


def test_a_firm_cut_two_days_before_cannot_give_this_fit():
    assert truth_behind(LIKE_GUANGDONG, ERRORS["traced from 2 days before"]) is None


def test_events_share_infection_and_not_incubation():
    event = np.repeat([4, 1, 7], 40)
    dates = draw_dates(LIKE_GUANGDONG, event, np.random.default_rng(1))
    for number in (1, 4, 7):
        own = dates[event == number]
        assert len(np.unique(own[:, 0])) == 1
        assert len(np.unique(own[:, 2])) > 3


def test_grouping_pairs_widens_the_interval():
    ill = np.repeat(np.arange(15), 6)
    study = Study(draw_dates(LIKE_GUANGDONG, ill, np.random.default_rng(2)), ill)
    alone, together = (interval_by_group(study, group, 60, 1)["interval"] for group in (np.arange(90), ill))
    assert together[1] - together[0] > 1.3 * (alone[1] - alone[0])


def test_an_outbreak_that_changed_is_told_from_one_that_did_not(outbreak):
    assert early_and_late(outbreak, 60, 1)["p"] > 0.05
    late = outbreak.ill >= np.median(outbreak.ill)
    dates = outbreak.dates.copy()
    dates[late] -= [4, 4, 4]  # Four days earlier, on both the window and the day of symptoms.
    changed = Study(dates, outbreak.ill)
    found = early_and_late(changed, 60, 1)
    assert found["p"] < 0.05
    assert found["share"][1] > found["share"][0] + 0.2


def test_following_an_outbreak(outbreak):
    course = follow(outbreak, lambda generator: draw_dates(LIKE_GUANGDONG, np.arange(93), generator), 20, 1)
    first, last = list(course.values())[0], list(course.values())[-1]
    assert first["pairs"] < last["pairs"] == 93
    assert first["incubation change expected"][0] < 0 < first["share change expected"][0]
    assert last["share change expected"] == [0, 0, 0]
    assert changing(outbreak)(np.random.default_rng(1)).shape == (93, 3)


def test_days_of_symptoms_are_counted():
    study = Study(np.array([[0, 0, 4], [0, 0, 5], [0, 0, 3], [-2, 0, 4]]), np.array([1, 1, 2, 2]))
    found = on_the_day(study, LIKE_GUANGDONG)
    assert (found["known"], found["largest event"]) == (3, 2)
    assert 0 < found["expected"] < 1


def test_study_runs_without_the_published_pairs(tmp_path, capsys):
    main(["--repetitions", "3", "--output", str(tmp_path / "out.json")])
    printed = capsys.readouterr().out
    assert "MADE-UP pairs" in printed
    assert (tmp_path / "out.json").stat().st_size > 1000


def test_made_up_outbreak_is_like_the_published_one(outbreak):
    assert len(outbreak.ill) == 93
    assert fit_times(outbreak.records()).share_before == pytest.approx(LIKE_GUANGDONG.share_before, abs=0.12)
