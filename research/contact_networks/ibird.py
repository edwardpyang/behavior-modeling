"""Audit a copy of the i-Bird contact records, and state what they do and do not support.

The i-Bird study recorded close-proximity interactions between the patients and staff of a French hospital in 2009. It
is described in Obadia et al, PLOS Computational Biology 2015 (https://doi.org/10.1371/journal.pcbi.1004170). The
release at https://doi.org/10.6084/m9.figshare.1290932 carries no license, so no row of it is in this repository:
``--contacts`` reads a copy kept outside it, and ``--manifest`` writes the run's counts outside it as well. Without
``--contacts`` the audit runs on the small **made-up** fixture beside this file and says so.

That release holds observed contacts alone. The admission dates and staff schedules a forecast needs, to say who could
have met whom on a day, are not in it. ``--roster`` reads a dated roster from another source, in the two-column form
below, and the audit then reports the people on one side only instead of assuming that identifiers line up.

Both files are semicolon-separated, with the columns named in ``CONTACT_FIELDS`` and ``ROSTER_FIELDS``. A leading
unnamed column, which R writes for row names, is dropped. One contact row is one sensor's reading of another, so a pair
usually appears twice a day, once from each side. The two readings are never added: a pair-day is one contact, and its
duration is the mean of the readings it has, with the smallest and largest kept beside it.
"""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from socialsim.arrays import Array
from socialsim.manifest import manifest

# Reported by Obadia et al, 2015, for 2009-07-01 to 2009-10-25. Published totals only: nothing here is tuned to match.
PUBLISHED_INTERACTIONS = 85_025
PUBLISHED_PARTICIPANTS = 590
FIGSHARE = "https://doi.org/10.6084/m9.figshare.1290932"
CONTACT_FIELDS = ("from", "to", "day", "length")
ROSTER_FIELDS = ("person", "day")
FIXTURE = Path(__file__).parent / "fixtures"
REPOSITORY = Path(__file__).resolve().parents[2]

RECORDED, OUTAGE, VERIFIED_ZERO, UNRESOLVED = "recorded", "known outage", "verified zero contact", "unresolved empty"


class Row(NamedTuple):
    """One directed reading: whose sensor recorded whom, on which day, for how many seconds."""

    source: str
    target: str
    day: str
    length: int


class Scheduled(NamedTuple):
    """One person who was due to be present on one day, from a source other than the contact records."""

    person: str
    day: str


@dataclass(frozen=True)
class Contacts:
    """Pair-days, with each pair ordered by name and each day of the span present, [pair-days] unless stated.

    ``day`` indexes ``days``, and ``left`` and ``right`` index ``people``. ``mean``, ``least`` and ``most`` are seconds
    from the one or two readings of that pair-day, which are never added. ``readings`` counts them.
    """

    people: tuple[str, ...]
    days: tuple[str, ...]
    day: Array
    left: Array
    right: Array
    mean: Array
    least: Array
    most: Array
    readings: Array

    @property
    def pair_days(self) -> int:
        """Number of pair-days, counting either direction once."""
        return int(self.day.size)

    def recorded_on(self, day: str) -> Array:
        """Return which pair-days fall on a day, [pair-days]."""
        found: Array = self.day == self.days.index(day)
        return found


@dataclass(frozen=True)
class Audit:
    """What a copy of the records accounts for. Counts only: no identifier of any person leaves this object."""

    contacts: Contacts
    rows: int
    duplicate_rows: int
    quarantined_rows: int
    quarantined_pair_days: int
    ordered_pair_days: int
    reciprocal: int
    one_direction: int
    conflicting: int
    people: int
    day_kinds: dict[str, tuple[str, ...]]
    roster_people: int | None
    roster_days: int | None
    scheduled_only: int | None  # Scheduled people with no recorded contact at all: the isolates a forecast must keep.
    recorded_only: int | None

    @property
    def accounted(self) -> int:
        """Rows the audit places, which must equal ``rows``."""
        return self.duplicate_rows + self.quarantined_rows + 2 * self.reciprocal + self.one_direction

    @property
    def complete(self) -> bool:
        """Whether every input row is accounted for."""
        return self.accounted == self.rows

    def counts(self) -> dict[str, Any]:
        """Return the audit as plain numbers, for a run manifest."""
        return {
            "rows": self.rows,
            "accounted": self.accounted,
            "people": self.people,
            "pair_days": self.contacts.pair_days,
            "ordered_pair_days": self.ordered_pair_days,
            "reciprocal": self.reciprocal,
            "one_direction": self.one_direction,
            "conflicting_durations": self.conflicting,
            "excluded": {
                "exact duplicate rows": self.duplicate_rows,
                "quarantined readings": self.quarantined_rows,
                "quarantined pair-days": self.quarantined_pair_days,
            },
            "days": {kind: list(days) for kind, days in self.day_kinds.items()},
            "roster": {
                "people": self.roster_people,
                "days": self.roster_days,
                "scheduled but never recorded": self.scheduled_only,
                "recorded but not scheduled": self.recorded_only,
            },
        }


def _table(path: Path, fields: Sequence[str]) -> list[list[str]]:
    """Read a semicolon-separated file, check its column names and drop a leading unnamed row-name column."""
    with path.open(newline="") as lines:
        rows = list(csv.reader(lines, delimiter=";"))
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [name.strip('"') for name in rows[0]]
    if header[-len(fields) :] != list(fields):
        raise ValueError(f"{path} names its columns {header}, which does not end in {list(fields)}")
    found = []
    for number, row in enumerate(rows[1:], start=2):
        if not row:
            continue
        if len(row) not in (len(fields), len(fields) + 1):
            raise ValueError(f"{path} line {number} has {len(row)} fields, not {len(fields)}")
        found.append([value.strip('"') for value in row[-len(fields) :]])
    return found


def _day(value: str, path: Path, number: int) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as err:
        raise ValueError(f"{path} line {number} has the day {value!r}, which is not a date") from err


def read_contacts(path: Path) -> list[Row]:
    """Read directed readings from a copy of the release's daily contact file."""
    rows = []
    for number, (source, target, day, length) in enumerate(_table(path, CONTACT_FIELDS), start=2):
        if source == target:
            raise ValueError(f"{path} line {number} records a person with themselves")
        if not length.isdigit():
            raise ValueError(f"{path} line {number} has the length {length!r}, which is not a whole number of seconds")
        rows.append(Row(source, target, _day(day, path, number), int(length)))
    return rows


def read_roster(path: Path) -> list[Scheduled]:
    """Read a dated roster of who was due to be present, from a source other than the contact records."""
    return [Scheduled(person, _day(day, path, number)) for number, (person, day) in enumerate(_table(path, ROSTER_FIELDS), start=2)]


def span(days: Iterable[str]) -> tuple[str, ...]:
    """Return every calendar day from the first to the last, so that a day without a reading is visible."""
    dates = sorted(date.fromisoformat(day) for day in days)
    if not dates:
        return ()
    return tuple((dates[0] + timedelta(days=step)).isoformat() for step in range((dates[-1] - dates[0]).days + 1))


def canonical(rows: Sequence[Row], days: Sequence[str] | None = None) -> tuple[Contacts, dict[str, int]]:
    """Turn directed readings into pair-days, and return them with the readings each exclusion removed.

    Exact duplicate rows are removed before grouping. Readings of the same ordered pair-day that disagree cannot be
    told apart, so every reading of that ordered pair-day is quarantined and none of them reaches a contact.
    """
    unique = sorted(set(rows))
    duplicates = len(rows) - len(unique)
    ordered: dict[tuple[str, str, str], list[int]] = {}
    for row in unique:
        ordered.setdefault((row.source, row.target, row.day), []).append(row.length)
    quarantined = {key: lengths for key, lengths in ordered.items() if len(lengths) > 1}
    pairs: dict[tuple[str, str, str], list[int]] = {}
    for (source, target, day), lengths in ordered.items():
        if (source, target, day) in quarantined:
            continue
        left, right = sorted((source, target))
        pairs.setdefault((left, right, day), []).extend(lengths)
    people = tuple(sorted({name for row in unique for name in (row.source, row.target)}))
    calendar = tuple(days) if days is not None else span(row.day for row in unique)
    keys = sorted(pairs)
    place = {name: number for number, name in enumerate(people)}
    where = {day: number for number, day in enumerate(calendar)}
    missing = {day for _, _, day in keys} - set(where)
    if missing:
        raise ValueError(f"the readings cover {sorted(missing)}, which the given days leave out")
    readings = [pairs[key] for key in keys]
    contacts = Contacts(
        people=people,
        days=calendar,
        day=np.array([where[key[2]] for key in keys], int),
        left=np.array([place[key[0]] for key in keys], int),
        right=np.array([place[key[1]] for key in keys], int),
        mean=np.array([float(np.mean(lengths)) for lengths in readings], float),
        least=np.array([min(lengths) for lengths in readings], float),
        most=np.array([max(lengths) for lengths in readings], float),
        readings=np.array([len(lengths) for lengths in readings], int),
    )
    excluded = {
        "duplicate_rows": duplicates,
        "quarantined_rows": sum(len(lengths) for lengths in quarantined.values()),
        "quarantined_pair_days": len(quarantined),
    }
    return contacts, excluded


def audit(
    rows: Sequence[Row],
    roster: Sequence[Scheduled] | None = None,
    outages: Sequence[str] = (),
    verified_zero: Sequence[str] = (),
) -> Audit:
    """Account for every reading, and classify every day of the span.

    A day of the span with no reading is an unresolved gap unless it is named in ``outages`` or ``verified_zero``. The
    three are kept apart because the records cannot tell a sensor that failed from a day on which nobody met.
    """
    declared = set(outages) | set(verified_zero)
    if both := set(outages) & set(verified_zero):
        raise ValueError(f"{sorted(both)} cannot be both an outage and a verified zero-contact day")
    scheduled_days = {entry.day for entry in roster} if roster is not None else set()
    contacts, excluded = canonical(rows, span(set(span(row.day for row in rows)) | declared | scheduled_days))
    kinds: dict[str, list[str]] = {RECORDED: [], OUTAGE: [], VERIFIED_ZERO: [], UNRESOLVED: []}
    for day in contacts.days:
        if contacts.recorded_on(day).any():
            kinds[RECORDED].append(day)
        elif day in set(outages):
            kinds[OUTAGE].append(day)
        elif day in set(verified_zero):
            kinds[VERIFIED_ZERO].append(day)
        else:
            kinds[UNRESOLVED].append(day)
    reciprocal = int((contacts.readings == 2).sum())
    scheduled = {entry.person for entry in roster} if roster is not None else None
    seen = set(contacts.people)
    return Audit(
        contacts=contacts,
        rows=len(rows),
        duplicate_rows=excluded["duplicate_rows"],
        quarantined_rows=excluded["quarantined_rows"],
        quarantined_pair_days=excluded["quarantined_pair_days"],
        ordered_pair_days=2 * reciprocal + int((contacts.readings == 1).sum()),
        reciprocal=reciprocal,
        one_direction=int((contacts.readings == 1).sum()),
        conflicting=int(((contacts.readings == 2) & (contacts.least != contacts.most)).sum()),
        people=len(contacts.people),
        day_kinds={kind: tuple(days) for kind, days in kinds.items()},
        roster_people=None if scheduled is None else len(scheduled),
        roster_days=None if roster is None else len(scheduled_days),
        scheduled_only=None if scheduled is None else len(scheduled - seen),
        recorded_only=None if scheduled is None else len(seen - scheduled),
    )


def reconcile(found: Audit, published: int = PUBLISHED_INTERACTIONS) -> dict[str, Any]:
    """Compare the pair-days in a copy with the daily interactions the 2015 paper published.

    Nothing here is tuned to close the gap. The terms are reported so that a reader can see which of them could.
    """
    kinds = found.day_kinds
    return {
        "published_interactions": published,
        "published_participants": PUBLISHED_PARTICIPANTS,
        "pair_days": found.contacts.pair_days,
        "ordered_pair_days": found.ordered_pair_days,
        "gap_to_published": published - found.contacts.pair_days,
        "people": found.people,
        "period": {
            "first": found.contacts.days[0] if found.contacts.days else None,
            "last": found.contacts.days[-1] if found.contacts.days else None,
            "days_in_span": len(found.contacts.days),
            "days_recorded": len(kinds[RECORDED]),
        },
        "edge_definition": "one pair-day for each unordered pair, from one or two readings, never added",
        "filtering": {"exact duplicate rows": found.duplicate_rows, "quarantined readings": found.quarantined_rows},
    }


def source_of(path: Path, version: str, terms: str) -> dict[str, str]:
    """Identify a copy of an external file by name, version, checksum and its own terms, and not by its contents.

    The terms belong to each source, because a roster and a contact file usually come from different releases.
    """
    return {"file": path.name, "version": version, "license": terms, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def outside_repository(path: Path) -> Path:
    """Return a path for the run manifest, refusing one inside this repository."""
    resolved = path.resolve()
    if resolved == REPOSITORY or REPOSITORY in resolved.parents:
        raise ValueError(f"{resolved} is inside {REPOSITORY}, and a manifest of external records belongs outside it")
    return resolved


def run_manifest(found: Audit, sources: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Describe one audit for a private run manifest: sources with their terms, coverage, reconciliation, exclusions."""
    return manifest({"study": "i-Bird contact records", "sources": list(sources), "audit": found.counts(), "reconciliation": reconcile(found)})


def main(argv: list[str] | None = None) -> None:
    """Audit a copy of the records, or the made-up fixture, and print counts only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contacts", type=Path, help=f"A copy of the daily contact file from {FIGSHARE}. Keep it outside this repository.")
    parser.add_argument("--roster", type=Path, help="A dated roster of who was due to be present, from another source.")
    parser.add_argument("--outage", action="append", default=[], metavar="DAY", help="A day whose records are known to be missing.")
    parser.add_argument("--verified-zero", action="append", default=[], metavar="DAY", help="A day verified to have had no contact.")
    parser.add_argument("--version", default="unverified", help="The version or commit the copies come from.")
    parser.add_argument("--license", default="unverified", help="The terms the contact file was released under, verified for that source alone.")
    parser.add_argument("--roster-license", default="unverified", help="The terms the roster was released under, verified for that source alone.")
    parser.add_argument("--manifest", type=Path, help="Write the run manifest here as JSON. It must be outside this repository.")
    args = parser.parse_args(argv)

    made_up = args.contacts is None
    contacts_path = FIXTURE / "made-up-contacts.csv" if made_up else args.contacts
    roster_path = FIXTURE / "made-up-roster.csv" if made_up and args.roster is None else args.roster
    if made_up:
        print("No external records were read. These counts come from the MADE-UP fixture in this repository.")
        print(f"The release at {FIGSHARE} holds observed contacts only: it has no admission dates and no staff schedule.")
    rows = read_contacts(contacts_path)
    roster = read_roster(roster_path) if roster_path is not None else None
    found = audit(rows, roster, args.outage, args.verified_zero)

    print(f"{found.rows} readings from {contacts_path.name}, sha256 {hashlib.sha256(contacts_path.read_bytes()).hexdigest()[:12]}")
    print(f"  accounted for: {found.accounted} ({'every reading' if found.complete else 'NOT every reading'})")
    print(f"  {found.contacts.pair_days} pair-days among {found.people} people, {found.reciprocal} from both sides, {found.one_direction} from one")
    print(f"  {found.conflicting} pair-days whose two readings disagree on duration; mean kept, smallest and largest beside it")
    print(f"  excluded: {found.duplicate_rows} exact duplicate readings, {found.quarantined_rows} quarantined")
    print(f"            from {found.quarantined_pair_days} ordered pair-days whose readings cannot be told apart")
    for kind, days in found.day_kinds.items():
        print(f"  days {kind}: {len(days)}" + (f" ({', '.join(days)})" if days and kind != RECORDED else ""))
    if roster is None:
        print("  roster: none given, so who could have met whom is unknown and no forecast can be scored")
    else:
        print(f"  roster: {found.roster_people} people on {found.roster_days} days")
        print(f"          {found.scheduled_only} scheduled but never recorded, {found.recorded_only} recorded but not scheduled")
    gap = reconcile(found)["gap_to_published"]
    print(f"  published daily interactions {PUBLISHED_INTERACTIONS} among {PUBLISHED_PARTICIPANTS} participants, residual gap {gap} (not tuned)")

    if args.manifest:
        destination = outside_repository(args.manifest)
        sources = [source_of(contacts_path, args.version, args.license)]
        if roster_path is not None:
            sources.append(source_of(roster_path, args.version, args.roster_license))
        destination.write_text(json.dumps(run_manifest(found, sources), indent=2, sort_keys=True))
        print(f"  manifest written to {destination}")


if __name__ == "__main__":
    main()
