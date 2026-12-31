import json

import numpy as np
import pytest
from copenhagen import (
    ANY_SCAN,
    EMPTY,
    OUTSIDE,
    SLOT,
    STRICT_SIGNAL,
    TEST_DAYS,
    TRAINING_DAYS,
    WITHOUT_CONTACTS,
    Scans,
    evaluate,
    main,
    observe,
    pair_numbers,
    read_genders,
    read_proximity,
)
from forecasts import WITH_PAIRS, WITHOUT_PAIRS

DAYS = TRAINING_DAYS + TEST_DAYS
PEOPLE = 8
GENDERS = dict.fromkeys(range(PEOPLE - 1), 0) | {1: 1, 3: 1, 5: 1}  # The last person has no gender on purpose.
HEADER = "# timestamp,user_a,user_b,rssi"


def rows(generator=None, days=DAYS, people=PEOPLE - 1, absent=(), silent=()):
    """Return made-up scan rows: everyone scans every day, meets at random, and some are absent or alone."""
    generator = generator or np.random.default_rng(4)
    made = []
    for day in range(days):
        stamp = day * 86_400
        for person in range(people):
            if (day, person) in absent:
                continue
            made.append((stamp, person, EMPTY, 0))
        for one in range(people):
            for other in range(one + 1, people):
                if {(day, one), (day, other)} & set(absent) or (day, one) in silent or (day, other) in silent:
                    continue
                if generator.random() < (0.5 if (one + other) % 2 else 0.1):
                    made.append((stamp + SLOT, one, other, -60))
    return made


def scans_of(made):
    table = np.array(made, np.int64).reshape(-1, 4)
    return Scans(table[:, 0] // 86_400, table[:, 1], table[:, 2], table[:, 3])


def write(path, made, header=HEADER):
    path.write_text(header + "\n" + "\n".join(",".join(str(value) for value in row) for row in made) + "\n")
    return path


def test_reading_the_release_layout(tmp_path):
    made = [(0, 0, EMPTY, 0), (300, 0, 1, -62), (300, 2, OUTSIDE, -80)]
    scans = read_proximity(write(tmp_path / "bt.csv", made))
    assert scans.day.tolist() == [0, 0, 0]
    assert scans.user_b.tolist() == [EMPTY, 1, OUTSIDE]
    assert scans.signal.tolist() == [0, -62, -80]
    genders = read_genders(write(tmp_path / "g.csv", [(0, 1), (1, 0)], "# user,female"))
    assert genders == {0: 1, 1: 0}


def test_bad_input_is_refused_at_the_boundary(tmp_path):
    for made, header, message in (
        ([(0, 0, EMPTY, 0)], "# timestamp,user_a,user_b", "not \\['timestamp'"),
        ([(0, 0, EMPTY)], HEADER, "fields, not 4"),
        ([(1, 0, EMPTY, 0)], HEADER, "whole number of 300-second slots"),
        ([(0, -5, EMPTY, 0)], HEADER, "negative identifier"),
    ):
        with pytest.raises(ValueError, match=message):
            read_proximity(write(tmp_path / "bt.csv", made, header))
    path = tmp_path / "bt.csv"
    path.write_text(HEADER + "\n0,0,-1,later\n")
    with pytest.raises(ValueError, match="not a whole number"):
        read_proximity(path)


def test_pair_numbers_match_the_layout_order():
    observed = observe(scans_of(rows()), GENDERS)
    left, right = observed.layout.left, observed.layout.right
    assert pair_numbers(left, right, len(observed.people)).tolist() == list(range(left.size))
    assert pair_numbers(right, left, len(observed.people)).tolist() == list(range(left.size))  # Either way round.


def test_a_person_without_a_gender_is_excluded_and_counted():
    observed = observe(scans_of(rows(people=PEOPLE)), GENDERS)
    assert len(observed.people) == PEOPLE - 1
    assert PEOPLE - 1 not in observed.people
    assert observed.excluded["scanning participants with no gender"] == 1
    assert observed.excluded["contact rows dropped with an excluded person"] > 0


def test_an_empty_scan_keeps_a_person_covered_with_no_contact():
    """The point of this dataset: a device that saw nobody is evidence about the person, not about whom they met."""
    silent = {(5, 2)}
    observed = observe(scans_of(rows(silent=silent)), GENDERS)
    assert observed.covered[5, 2]
    assert observed.alone()[5, 2]
    assert not observed.met[5][observed.layout.left == 2].any()
    assert not observed.met[5][observed.layout.right == 2].any()
    with_person = (observed.layout.left == 2) | (observed.layout.right == 2)
    assert observed.eligible[5][with_person].all()  # Still in the denominator.


def test_an_absent_person_is_not_eligible():
    observed = observe(scans_of(rows(absent={(4, 3)})), GENDERS)
    assert not observed.covered[4, 3]
    with_person = (observed.layout.left == 3) | (observed.layout.right == 3)
    assert not observed.eligible[4][with_person].any()
    assert observed.eligible[3][with_person].all()


def test_coverage_without_contacts_ignores_the_contact_rows():
    made = [(0, 0, 1, -60), (0, 1, EMPTY, 0), (0, 2, OUTSIDE, -90), (0, 3, EMPTY, 0), (0, 4, EMPTY, 0), (0, 5, EMPTY, 0), (0, 6, EMPTY, 0)]
    loose = observe(scans_of(made), GENDERS, ANY_SCAN)
    strict = observe(scans_of(made), GENDERS, WITHOUT_CONTACTS)
    assert loose.covered[0, 0] and loose.covered[0, 1]
    assert not strict.covered[0, 0]  # Person 0 only ever appears in a contact row.
    assert strict.covered[0, 1] and strict.covered[0, 2]
    assert loose.met[0].sum() == strict.met[0].sum() == 1  # The contact itself is unchanged.
    with pytest.raises(ValueError, match="is not one of"):
        observe(scans_of(made), GENDERS, "whatever it likes")


def test_a_weak_signal_is_dropped_only_by_the_sensitivity():
    made = rows() + [(0, 0, 1, STRICT_SIGNAL - 10)]
    loose = observe(scans_of(made), GENDERS, ANY_SCAN)
    cut = observe(scans_of(made), GENDERS, ANY_SCAN, STRICT_SIGNAL)
    assert cut.met.sum() < loose.met.sum()
    assert cut.covered.sum() == loose.covered.sum()  # A weak reading still shows the device was scanning.


def test_the_score_covers_only_pairs_eligible_on_both_days():
    absent = {(TRAINING_DAYS, 2), (TRAINING_DAYS + 3, 4)}
    observed = observe(scans_of(rows(absent=absent)), GENDERS)
    result = evaluate(observed)
    assert result.scored_days == TEST_DAYS
    pairs = observed.layout.left.size
    people = len(observed.people)
    # An absence removes that person's pairs from the day itself and from the day after, whose yesterday is missing.
    assert result.scored_pairs[0] == pairs - (people - 1)
    assert result.scored_pairs[1] == pairs - (people - 1)
    assert result.scored_pairs[2] == pairs
    assert result.scored_pairs[3] == pairs - (people - 1)
    assert result.scored_pairs[4] == pairs - (people - 1)
    assert result.scored_pairs[5] == pairs
    assert "true chances" not in result.scores  # Real records have none, so that forecast is left out.
    assert all(0 <= score <= 1 for score in result.scores.values())
    assert {item.pair for item in result.comparisons} == set(WITH_PAIRS)
    assert {item.other for item in result.comparisons} == set(WITHOUT_PAIRS)
    assert all(len(item.daily) == TEST_DAYS for item in result.comparisons)


def test_a_day_with_nobody_eligible_is_skipped():
    absent = {(day, person) for day in (TRAINING_DAYS + 2,) for person in range(PEOPLE - 1)}
    observed = observe(scans_of(rows(absent=absent)), GENDERS)
    result = evaluate(observed)
    assert result.scored_days == TEST_DAYS - 2  # The empty day, and the day after it, whose yesterday is gone.
    assert all(number > 0 for number in result.scored_pairs if number)


def test_too_few_days_is_refused():
    with pytest.raises(ValueError, match="fewer than the 21 \\+ 7"):
        evaluate(observe(scans_of(rows(days=10)), GENDERS))


def test_reading_the_rows_in_another_order_changes_nothing():
    made = rows(absent={(2, 1)}, silent={(6, 3)})
    forwards = observe(scans_of(made), GENDERS)
    backwards = observe(scans_of(list(reversed(made))), GENDERS)
    assert forwards.people == backwards.people
    assert np.array_equal(forwards.met, backwards.met)
    assert np.array_equal(forwards.covered, backwards.covered)
    assert forwards.counts() == backwards.counts()
    assert evaluate(forwards).scores == evaluate(backwards).scores


def test_later_days_do_not_change_what_was_fitted():
    """A forecast may not see the test days. Removing their contacts must leave the training days untouched."""
    made = rows()
    kept = [row for row in made if row[0] // 86_400 < TRAINING_DAYS]
    whole, training_only = observe(scans_of(made), GENDERS), observe(scans_of(kept), GENDERS)
    assert np.array_equal(whole.met[:TRAINING_DAYS], training_only.met[:TRAINING_DAYS])
    assert np.array_equal(whole.covered[:TRAINING_DAYS], training_only.covered[:TRAINING_DAYS])


def test_counts_hold_numbers_only():
    observed = observe(scans_of(rows()), GENDERS)
    written = json.dumps(observed.counts())
    assert "people" in written
    assert observed.counts()["recorded_pair_days"] == int((observed.met & observed.eligible).sum())
    assert observed.counts()["covered_person_days_without_a_contact"] == int(observed.alone().sum())


def test_main_prints_every_reading_and_writes_a_manifest(tmp_path, capsys):
    proximity = write(tmp_path / "bt_symmetric.csv", rows())
    genders = write(tmp_path / "genders.csv", sorted(GENDERS.items()), "# user,female")
    destination = tmp_path / "run.json"
    main(["--proximity", str(proximity), "--genders", str(genders), "--manifest", str(destination)])
    printed = capsys.readouterr().out
    assert "primary rule" in printed
    assert f"sensitivity: {WITHOUT_CONTACTS}" in printed
    assert f"sensitivity: signal at least {STRICT_SIGNAL}" in printed
    assert "Positive favors the pair forecast" in printed
    written = json.loads(destination.read_text())
    assert set(written["config"]["readings"]) == {"primary rule", f"sensitivity: {WITHOUT_CONTACTS}", f"sensitivity: signal at least {STRICT_SIGNAL}"}
    assert written["config"]["rules"] == {"training_days": TRAINING_DAYS, "test_days": TEST_DAYS, "strict_signal": STRICT_SIGNAL}
    assert [source["license"] for source in written["config"]["sources"]] == ["none stated on the record"] * 2


def test_a_manifest_may_not_be_written_into_this_repository(tmp_path):
    proximity = write(tmp_path / "bt_symmetric.csv", rows())
    genders = write(tmp_path / "genders.csv", sorted(GENDERS.items()), "# user,female")
    with pytest.raises(ValueError, match="belongs outside it"):
        main(["--proximity", str(proximity), "--genders", str(genders), "--manifest", "research/contact_networks/run.json"])


def test_the_secondary_views_score_part_of_the_pairs():
    """Where no contact was recorded yesterday a tie has to appear; where two were, one has to repeat."""
    observed = observe(scans_of(rows()), GENDERS)
    result = evaluate(observed)
    assert set(result.views) == {"pairs with no contact yesterday", "pairs recorded on both preceding days"}
    for scores in result.views.values():
        assert set(scores) == set(result.scores)
        assert all(np.isfinite(score) for score in scores.values())
    # A pair that met on neither day is easy, so errors there are smaller than over every eligible pair.
    assert result.views["pairs with no contact yesterday"]["group rates"] < result.scores["group rates"]
    assert result.views["pairs recorded on both preceding days"]["group rates"] > result.scores["group rates"]


def test_the_share_within_a_gender_is_compared_with_the_forecasts():
    observed = observe(scans_of(rows()), GENDERS)
    result = evaluate(observed)
    assert set(result.shares) == {"observed", *result.scores}
    assert 0 <= result.shares["observed"] <= 1
    # Group rates know only the pair of groups, so their share is the one the groups imply, not the recorded one.
    assert all(0 <= share <= 1 for share in result.shares.values())
    assert abs(result.shares["pair history"] - result.shares["observed"]) < 0.2
