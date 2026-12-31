import numpy as np
import presymptomatic
import pytest
from presymptomatic import (
    ERRORS,
    LIKE_GUANGDONG,
    METHODS,
    Study,
    changing,
    describe_truth,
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
    trend,
    truth_behind,
    two_sided,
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


# Standard errors of the four fitted numbers in 93 pairs.
SPREAD = np.array([0.26, 0.09, 0.06, 0.17])


def test_truth_behind_a_fit_gives_that_fit_back():
    dates = ERRORS["infector's day misremembered by 1 (sd)"]
    behind, miss = truth_behind(LIKE_GUANGDONG, SPREAD, dates)
    assert miss < 0.05
    # Errors in the zero of the clock add their variance to the spread of times and leave the means alone.
    assert behind.sd == pytest.approx((LIKE_GUANGDONG.sd**2 - 1) ** 0.5, abs=0.03)
    assert behind.mean == pytest.approx(LIKE_GUANGDONG.mean, abs=0.01)
    assert behind.incubation_mean == pytest.approx(5.8, abs=0.02)


def test_tracing_limits_can_hide_a_lot_or_be_ruled_out(monkeypatch):
    monkeypatch.setattr(presymptomatic, "STARTS", ((0, 0),))  # One search is enough here, and saves time.
    four, two = (truth_behind(LIKE_GUANGDONG, SPREAD, ERRORS[f"traced from {days} days before"]) for days in (4, 2))
    assert four.miss < 1 < two.miss
    assert four.world.share_before > 0.9
    assert describe_truth(four).startswith("about")
    assert describe_truth(two).startswith("nothing close")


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


def test_grouped_interval_holds_95_percent(monkeypatch):
    """With an average in place of the fit, the interval must match the one for a mean."""

    class Average:
        def __init__(self, records):
            self.share_before = records.count @ records.first / records.count.sum()

    monkeypatch.setattr(presymptomatic, "fit_times", Average)
    first = np.random.default_rng(1).integers(-50, 50, 200)
    study = Study(np.stack([first, first, np.full(200, 60)], 1), np.arange(200))
    low, high = interval_by_group(study, study.ill, 4000, 1)["interval"]
    assert high - low == pytest.approx(2 * 1.96 * first.std() / 200**0.5, rel=0.06)


def shifted(ill, days):
    """Return a made-up outbreak in which pairs whose infectors fell ill on some days were infected five days earlier."""
    dates = draw_dates(LIKE_GUANGDONG, np.arange(len(ill)), np.random.default_rng(4))
    return Study(np.where(np.isin(ill, days)[:, None], dates - 5, dates + 1), ill)


def test_cuts_keep_days_whole_and_leave_enough_pairs():
    ill = np.repeat([0, 2, 3, 7, 9], [15, 10, 12, 18, 25])
    cuts = early_and_late(shifted(ill, [7, 9]), 2, 1)["cuts"]
    assert [(row["late from"], row["pairs"]) for row in cuts] == [(3, [25, 55]), (7, [37, 43]), (9, [55, 25])]
    middle = cuts[1]["share"]
    assert middle[0] < 0.75 < 0.95 < middle[1]


def test_one_unusual_day_is_not_a_change():
    """The p-value counts days, not pairs. Shuffling pairs would call this significant."""
    ill = np.repeat(np.arange(6), 12)
    found = early_and_late(shifted(ill, [5]), 60, 1)
    last = found["cuts"][-1]
    assert last["share"][1] > last["share"][0] + 0.1
    assert last["p"] > 0.1
    assert found["any cut"]["p"] > 0.1


def test_a_change_over_many_days_is_found_in_either_direction(monkeypatch):
    monkeypatch.setattr(presymptomatic, "LEAST", 44)  # Fewer cuts, to save time.
    ill = np.repeat(np.arange(24), 4)
    for days, sign in ((np.arange(12, 24), 1), (np.arange(12), -1)):
        study = shifted(ill, days)
        found = early_and_late(study, 40, 1)
        middle = next(row for row in found["cuts"] if row["late from"] == 12)
        assert sign * (middle["share"][1] - middle["share"][0]) > 0.2
        assert middle["p"] < 0.05
        assert found["any cut"]["p"] < 0.05
        moved = trend(study, 1)["middle"]
        assert sign * moved["correlation"] < -0.4
        assert moved["p"] < 0.01


def test_workers_do_not_change_the_comparison():
    study = shifted(np.repeat(np.arange(6), 12), [4, 5])
    assert early_and_late(study, 6, 1) == early_and_late(study, 6, 1, workers=2)


def test_two_sided_p_by_hand():
    shuffled = np.array([-4, -1, 0, 1, 3, np.nan])
    assert two_sided(3, shuffled) == two_sided(-3, shuffled) == pytest.approx(3 / 6)


def test_a_pair_is_seen_once_both_people_are_ill():
    # The second person of the last pair fell ill three days before the infector did.
    study = Study(np.array([[0, 0, 4], [-6, -5, -3]]), np.array([1, 6]))
    assert [study.seen_by(day).tolist() for day in (4, 5, 6)] == [[False, False], [True, False], [True, True]]


def test_a_changing_outbreak_keeps_its_halves_apart():
    ill = np.repeat(np.arange(24), 4)
    study = shifted(ill, np.arange(12, 24))
    draws = [changing(study, 12)(np.random.default_rng(number)) for number in range(20)]
    early, late = (np.mean([dates[part, 0].mean() for dates in draws]) for part in (ill < 12, ill >= 12))
    assert early - late == pytest.approx(6, abs=1)


def test_following_an_outbreak(outbreak):
    course = follow(outbreak, lambda generator: draw_dates(LIKE_GUANGDONG, np.arange(93), generator), 20, 1)
    first, last = list(course.values())[0], list(course.values())[-1]
    assert first["pairs"] < last["pairs"] == 93
    assert first["incubation change expected"][0] < 0 < first["share change expected"][0]
    assert last["share change expected"] == [0, 0, 0]
    assert changing(outbreak, 9)(np.random.default_rng(1)).shape == (93, 3)


def test_days_of_symptoms_are_counted():
    study = Study(np.array([[0, 0, 4], [0, 0, 5], [0, 0, 3], [-2, 0, 4]]), np.array([1, 1, 2, 2]))
    fewer = on_the_day(Study(study.dates[:3], study.ill[:3]), LIKE_GUANGDONG)
    found = on_the_day(study, LIKE_GUANGDONG)
    assert (found["known"], found["largest event"]) == (3, 2)
    # Only pairs with an exact day can be known to be infected on it, so the last pair adds nothing.
    assert 0 < found["expected"] == fewer["expected"] < 1


def test_study_runs_without_the_published_pairs(tmp_path, capsys, monkeypatch):
    few = ("nothing", "infector's day misremembered by 1 (sd)", "outbreak growing 10% a day")
    monkeypatch.setattr(presymptomatic, "ERRORS", {name: ERRORS[name] for name in few})
    main(["--repetitions", "3", "--output", str(tmp_path / "out.json")])
    printed = capsys.readouterr().out
    assert "MADE-UP pairs" in printed
    assert (tmp_path / "out.json").stat().st_size > 1000


def test_made_up_outbreak_is_like_the_published_one(outbreak):
    assert len(outbreak.ill) == 93
    assert fit_times(outbreak.records()).share_before == pytest.approx(LIKE_GUANGDONG.share_before, abs=0.12)
