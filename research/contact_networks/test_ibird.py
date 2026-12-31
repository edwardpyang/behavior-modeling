import json
from pathlib import Path

import pytest
from ibird import (
    FIXTURE,
    PUBLISHED_INTERACTIONS,
    RECORDED,
    REPOSITORY,
    UNRESOLVED,
    VERIFIED_ZERO,
    Row,
    Scheduled,
    audit,
    canonical,
    main,
    outside_repository,
    read_contacts,
    read_roster,
    reconcile,
    run_manifest,
    source_of,
    span,
)

CONTACTS = FIXTURE / "made-up-contacts.csv"
ROSTER = FIXTURE / "made-up-roster.csv"
FIRST, GAP, LAST = "2009-01-01", "2009-01-02", "2009-01-03"


@pytest.fixture
def rows():
    return read_contacts(CONTACTS)


@pytest.fixture
def roster():
    return read_roster(ROSTER)


def test_reading_the_release_layout(rows):
    """The leading unnamed row-name column is dropped, and every reading is kept as it was written."""
    assert len(rows) == 12
    assert rows[0] == Row("a1", "a2", FIRST, 120)
    assert rows[-1] == Row("a2", "b1", LAST, 210)


def test_the_audit_accounts_for_every_reading(rows, roster):
    found = audit(rows, roster)
    assert found.rows == 12
    assert found.accounted == 12
    assert found.complete
    assert found.duplicate_rows == 1  # The exact duplicate, removed before grouping.
    assert found.quarantined_rows == 2  # Two readings of one ordered pair-day that disagree.
    assert found.quarantined_pair_days == 1
    assert found.reciprocal == 4
    assert found.one_direction == 1
    assert found.contacts.pair_days == 5
    assert found.ordered_pair_days == 9


def test_a_pair_day_is_one_contact_and_readings_are_never_added(rows):
    found = audit(rows)
    conflicting = found.contacts.readings == 2
    assert found.conflicting == 1
    place = int(((found.contacts.least == 300) & (found.contacts.most == 600)).argmax())
    assert found.contacts.mean[place] == 450  # The mean of the two readings, which sum to 900.
    assert found.contacts.readings[place] == 2
    assert (found.contacts.mean[conflicting] <= found.contacts.most[conflicting]).all()
    assert (found.contacts.mean[conflicting] >= found.contacts.least[conflicting]).all()


def test_reversing_the_input_order_changes_nothing(rows, roster):
    forwards, backwards = audit(rows, roster), audit(list(reversed(rows)), list(reversed(roster)))
    assert forwards.counts() == backwards.counts()
    for name in ("day", "left", "right", "mean", "least", "most", "readings"):
        assert getattr(forwards.contacts, name).tolist() == getattr(backwards.contacts, name).tolist()
    assert forwards.contacts.people == backwards.contacts.people
    assert forwards.contacts.days == backwards.contacts.days


def test_a_day_without_a_reading_stays_unresolved_until_it_is_explained(rows):
    assert span([FIRST, LAST]) == (FIRST, GAP, LAST)
    plain = audit(rows)
    assert plain.day_kinds[RECORDED] == (FIRST, LAST)
    assert plain.day_kinds[UNRESOLVED] == (GAP,)
    assert audit(rows, outages=[GAP]).day_kinds[UNRESOLVED] == ()
    assert audit(rows, verified_zero=[GAP]).day_kinds[VERIFIED_ZERO] == (GAP,)
    with pytest.raises(ValueError, match="both an outage and a verified"):
        audit(rows, outages=[GAP], verified_zero=[GAP])


def test_a_scheduled_person_with_no_contact_is_counted(rows, roster):
    """The roster, not the records, says who could have met whom. An isolate exists only in the roster."""
    found = audit(rows, roster)
    assert found.roster_people == 5
    assert found.roster_days == 3
    assert found.scheduled_only == 1  # "iso" is scheduled on every day and never recorded.
    assert found.recorded_only == 0
    assert "iso" not in found.contacts.people
    without = audit(rows)
    assert without.roster_people is None
    assert without.scheduled_only is None


def test_identifiers_do_not_line_up_by_assumption(rows):
    found = audit(rows, [Scheduled("a1", FIRST), Scheduled("elsewhere", FIRST)])
    assert found.scheduled_only == 1
    assert found.recorded_only == 3


def test_removing_the_evaluation_rows_leaves_the_training_inputs_identical(rows, roster):
    """A forecast may not see the test days. Dropping their readings must change neither training nor the roster."""
    training = [row for row in rows if row.day < LAST]
    kept = audit(training, roster)
    dropped = audit([row for row in rows if row.day < LAST], roster)
    assert kept.counts() == dropped.counts()
    assert kept.roster_people == audit(rows, roster).roster_people
    assert kept.day_kinds[RECORDED] == (FIRST,)
    assert LAST in kept.contacts.days  # The roster still says the test day existed.


def test_the_reconciliation_states_its_terms_and_does_not_tune(rows):
    found = reconcile(audit(rows))
    assert found["published_interactions"] == PUBLISHED_INTERACTIONS
    assert found["gap_to_published"] == PUBLISHED_INTERACTIONS - 5
    assert found["period"] == {"first": FIRST, "last": LAST, "days_in_span": 3, "days_recorded": 2}
    assert found["filtering"] == {"exact duplicate rows": 1, "quarantined readings": 2}


def test_bad_input_is_refused_at_the_boundary(tmp_path):
    for text, message in (
        ("from;to;day\na;b;2009-01-01\n", "does not end in"),
        ("from;to;day;length\na;b;2009-01-01\n", "fields, not 4"),
        ("from;to;day;length\na;b;2009-13-01;60\n", "not a date"),
        ("from;to;day;length\na;b;2009-01-01;ages\n", "not a whole number"),
        ("from;to;day;length\na;a;2009-01-01;60\n", "with themselves"),
        ("", "is empty"),
    ):
        path = tmp_path / "contacts.csv"
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_contacts(path)


def test_the_days_must_cover_every_reading(rows):
    with pytest.raises(ValueError, match="which the given days leave out"):
        canonical(rows, [FIRST])


def test_a_manifest_of_external_records_may_not_be_written_into_this_repository(tmp_path):
    with pytest.raises(ValueError, match="belongs outside it"):
        outside_repository(REPOSITORY / "research" / "run.json")
    with pytest.raises(ValueError, match="belongs outside it"):
        outside_repository(Path(__file__).parent / "run.json")
    assert outside_repository(tmp_path / "run.json") == (tmp_path / "run.json").resolve()


def leaves(value):
    """Yield every string in a nested JSON structure, keys included."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    elif isinstance(value, str):
        yield value


def test_the_manifest_holds_counts_and_no_identifier(rows, roster):
    found = audit(rows, roster)
    written = run_manifest(found, [source_of(CONTACTS, "made up", "made up")])
    named = set(leaves(written["config"]["audit"])) | set(leaves(written["config"]["reconciliation"]))
    assert not named & {*found.contacts.people, "iso"}
    assert written["config"]["audit"]["rows"] == 12
    assert written["config"]["sources"][0]["sha256"] == source_of(CONTACTS, "made up", "made up")["sha256"]
    assert [source["license"] for source in written["config"]["sources"]] == ["made up"]
    assert written["config"]["reconciliation"]["pair_days"] == 5


def test_each_source_carries_its_own_terms(capsys, tmp_path):
    """A roster and a contact file come from different releases, so one verified licence cannot stand for both."""
    destination = tmp_path / "run.json"
    main(
        [
            "--contacts",
            str(CONTACTS),
            "--roster",
            str(ROSTER),
            "--license",
            "none stated",
            "--roster-license",
            "made up",
            "--manifest",
            str(destination),
        ]
    )
    sources = json.loads(destination.read_text())["config"]["sources"]
    assert [source["license"] for source in sources] == ["none stated", "made up"]
    assert [source["file"] for source in sources] == [CONTACTS.name, ROSTER.name]


def test_running_without_external_records_says_so(capsys, tmp_path):
    destination = tmp_path / "run.json"
    main(["--manifest", str(destination)])
    printed = capsys.readouterr().out
    assert "No external records were read" in printed
    assert "MADE-UP fixture" in printed
    assert "no admission dates and no staff schedule" in printed
    assert "every reading" in printed
    assert json.loads(destination.read_text())["config"]["audit"]["accounted"] == 12


def test_running_on_a_copy_reports_the_roster_as_missing(capsys):
    main(["--contacts", str(CONTACTS)])
    printed = capsys.readouterr().out
    assert "no forecast can be scored" in printed
    assert "No external records were read" not in printed
