"""Score the pair forecasts on the Copenhagen Networks Study, where an empty scan records a device that saw nobody.

The release (Sapiezynski et al, Scientific Data, 2019, https://doi.org/10.6084/m9.figshare.7267433) holds four weeks
of Bluetooth proximity among more than 700 university students. Its `bt_symmetric.README` states that an empty scan is
written with ``user_b = -1`` and a non-participant device with ``user_b = -2``. Those rows are why this dataset can
carry the comparison that the i-Bird records cannot: they say a person's device was scanning, whatever it saw, so
eligibility is evidence about a person rather than a by-product of whom they met, and a covered person with no contact
stays in the denominator.

The figshare record states no license, so no row of it and no descriptive count of it belongs in this repository:
``--proximity`` and ``--genders`` read copies from paths outside it and ``--manifest`` writes the counts outside it
too. The forecast scores this prints are the study's own result and may be reported beside the citation.

These are university students, not patients and staff. Nothing here transfers to a hospital ward, and the only
attribute released with the contacts is gender, so the share within a group here is the share within a gender. The
rules below were fixed in `docs/plans/contact-networks-plan.md` before the first fit and none of them is chosen by
looking at a score.
"""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from forecasts import NAMES, WITH_PAIRS, WITHOUT_PAIRS, Layout, brier, forecasts, layout_of, return_error
from ibird import outside_repository

from socialsim.arrays import Array
from socialsim.manifest import manifest

SECONDS_IN_A_DAY = 86_400
SLOT = 300  # Seconds in one scan cycle, from the release.
EMPTY, OUTSIDE = -1, -2  # The codes bt_symmetric.README gives for a scan that found nobody and one that found others.
TRAINING_DAYS, TEST_DAYS = 21, 7  # Frozen in the plan before fitting.
STRICT_SIGNAL = -75  # A sensitivity only. The release documents no mapping from signal strength to distance.
PROXIMITY_FIELDS = ("timestamp", "user_a", "user_b", "rssi")
GENDER_FIELDS = ("user", "female")
ANY_SCAN, WITHOUT_CONTACTS = "any scan", "non-contact scans only"
COVERAGE_RULES = (ANY_SCAN, WITHOUT_CONTACTS)


class Scans(NamedTuple):
    """Every scan row of the release, as whole numbers, [rows] each."""

    day: Array
    user_a: Array
    user_b: Array
    signal: Array


@dataclass(frozen=True)
class Observed:
    """Contacts and coverage of one population over the days of the release.

    ``met`` and ``covered`` are [days, pairs] and [days, people]. ``people`` holds the released identifiers in the
    order the layout indexes them. Nothing here depends on the order the rows were read in.
    """

    people: tuple[int, ...]
    layout: Layout
    met: Array
    covered: Array
    coverage_rule: str
    signal_floor: int | None
    excluded: dict[str, int]

    @cached_property
    def eligible(self) -> Array:
        """Which pairs could have been recorded on each day, [days, pairs]: both people covered."""
        both: Array = self.covered[:, self.layout.left] & self.covered[:, self.layout.right]
        return both

    @property
    def days(self) -> int:
        """Days the release covers, whether or not anything was recorded on them."""
        return int(self.met.shape[0])

    def counts(self) -> dict[str, Any]:
        """Return the description as plain numbers, for a private run manifest."""
        covered_days = int(self.covered.sum())
        return {
            "people": len(self.people),
            "days": self.days,
            "pairs": int(self.layout.left.size),
            "coverage_rule": self.coverage_rule,
            "signal_floor": self.signal_floor,
            "covered_person_days": covered_days,
            "covered_person_days_without_a_contact": int(self.alone().sum()),
            "eligible_pair_days": int(self.eligible.sum()),
            "recorded_pair_days": int((self.met & self.eligible).sum()),
            "recorded_pair_days_outside_coverage": int((self.met & ~self.eligible).sum()),
            "excluded": dict(self.excluded),
        }

    def alone(self) -> Array:
        """Which people were covered on a day with no contact at all, [days, people]: the isolates of that day."""
        met_anyone = np.zeros(self.covered.shape, bool)
        for side in (self.layout.left, self.layout.right):
            np.logical_or.at(met_anyone.T, side, self.met.T)
        alone: Array = self.covered & ~met_anyone
        return alone


def _values(reader: Iterator[list[str]], fields: tuple[str, ...], path: Path) -> Iterator[int]:
    """Yield every field of every row as a whole number, checking the width of each row."""
    for number, row in enumerate(reader, start=2):
        if not row:
            continue
        if len(row) != len(fields):
            raise ValueError(f"{path} line {number} has {len(row)} fields, not {len(fields)}")
        for value in row:
            try:
                yield int(value)
            except ValueError as err:
                raise ValueError(f"{path} line {number} holds {value!r}, which is not a whole number") from err


def _table(path: Path, fields: tuple[str, ...]) -> Array:
    """Read a comma-separated file of whole numbers whose first line names its columns, after a ``#``.

    The rows stream into one array, because a release of several million scans does not fit in a list of lists.
    """
    with path.open(newline="") as lines:
        reader = csv.reader(lines)
        header = [name.strip().lstrip("# ").strip() for name in next(reader, [])]
        if header != list(fields):
            raise ValueError(f"{path} names its columns {header}, not {list(fields)}")
        flat: Array = np.fromiter(_values(reader, fields, path), np.int64)
    return flat.reshape(-1, len(fields))


def read_proximity(path: Path) -> Scans:
    """Read a copy of ``bt_symmetric.csv``, and keep the day each scan fell on."""
    rows = _table(path, PROXIMITY_FIELDS)
    timestamp = rows[:, 0]
    if timestamp.size and (timestamp % SLOT).any():
        raise ValueError(f"{path} holds a timestamp that is not a whole number of {SLOT}-second slots")
    if (rows[:, 1] < 0).any():
        raise ValueError(f"{path} holds a scanning participant with a negative identifier")
    return Scans(timestamp // SECONDS_IN_A_DAY, rows[:, 1], rows[:, 2], rows[:, 3])


def read_genders(path: Path) -> dict[int, int]:
    """Read a copy of ``genders.csv``, the only attribute the release publishes with the contacts."""
    return {int(user): int(female) for user, female in _table(path, GENDER_FIELDS)}


def pair_numbers(left: Array, right: Array, people: int) -> Array:
    """Return the place of each unordered pair in the layout's order, [pairs of the input]."""
    low, high = np.minimum(left, right), np.maximum(left, right)
    place: Array = low * people - low * (low + 1) // 2 + (high - low - 1)
    return place


def observe(scans: Scans, genders: dict[int, int], coverage_rule: str = ANY_SCAN, signal_floor: int | None = None) -> Observed:
    """Turn scan rows into contacts and coverage for the people the frozen rules keep.

    A person is covered on a day when their device produced a scan row of any kind. Under ``WITHOUT_CONTACTS`` only
    rows that found nobody or found a non-participant count, which cannot depend on which participant was met.
    """
    if coverage_rule not in COVERAGE_RULES:
        raise ValueError(f"{coverage_rule!r} is not one of {list(COVERAGE_RULES)}")
    scanning = set(np.unique(scans.user_a).tolist())
    kept = sorted(scanning & set(genders))
    widest = max([*kept, *scanning, 0]) + 1
    place = np.full(widest, -1, int)
    place[kept] = np.arange(len(kept))
    group = np.array([genders[person] for person in kept], int)
    layout = layout_of(group) if kept else layout_of(np.zeros(0, int))
    days = int(scans.day.max()) + 1 if scans.day.size else 0

    real = scans.user_b >= 0
    if signal_floor is not None:
        real &= scans.signal >= signal_floor

    def known(side: Array) -> Array:
        """Which rows name a person the rules keep, on this side of the scan."""
        inside_range = (side >= 0) & (side < widest)
        kept_here: Array = inside_range & (place[np.where(inside_range, side, 0)] >= 0)
        return kept_here

    inside = real & known(scans.user_a) & known(scans.user_b)
    met = np.zeros((days, layout.left.size), bool)
    if inside.any():
        left, right = place[scans.user_a[inside]], place[scans.user_b[inside]]
        met[scans.day[inside], pair_numbers(left, right, len(kept))] = True

    covered = np.zeros((days, len(kept)), bool)
    evidence = np.isin(scans.user_b, (EMPTY, OUTSIDE)) if coverage_rule == WITHOUT_CONTACTS else np.ones(scans.day.shape, bool)
    for side, mask in ((scans.user_a, evidence), (scans.user_b, evidence & real)):
        seen = mask & known(side)
        if seen.any():
            covered[scans.day[seen], place[side[seen]]] = True

    excluded = {
        "scanning participants with no gender": len(scanning - set(genders)),
        "gendered participants that never scanned": len(set(genders) - scanning),
        "scan rows of a non-participant device": int((scans.user_b == OUTSIDE).sum()),
        "scan rows that found nobody": int((scans.user_b == EMPTY).sum()),
        "contact rows dropped with an excluded person": int((real & ~inside).sum()),
    }
    return Observed(tuple(kept), layout, met, covered, coverage_rule, signal_floor, excluded)


def _day_error(chance: Array, truth: Array, scored: Array) -> float:
    """Return the mean squared error of one day over the pairs scored on it."""
    return float(((chance[scored] - truth[scored]) ** 2).mean())


class Comparison(NamedTuple):
    """One pair forecast against one that does not use pair identity, over the days both were scored on."""

    pair: str
    other: str
    daily: tuple[float, ...]
    mean: float

    @property
    def days_ahead(self) -> int:
        """Days on which the pair forecast scored lower, which is better."""
        return int(sum(day > 0 for day in self.daily))


@dataclass(frozen=True)
class Result:
    """What the frozen score says on one reading of one dataset."""

    scores: dict[str, float]
    returns: dict[str, float]
    comparisons: tuple[Comparison, ...]
    scored_days: int
    scored_pairs: tuple[int, ...]
    repeat_rate: float
    views: dict[str, dict[str, float]]
    shares: dict[str, float]

    def table(self) -> dict[str, Any]:
        """Return the result as plain numbers, for a manifest or a report."""
        return {
            "brier_x1000": {name: round(1000 * score, 3) for name, score in self.scores.items()},
            "return_fraction_error": {name: round(error, 4) for name, error in self.returns.items()},
            "scored_days": self.scored_days,
            "scored_pairs_by_day": list(self.scored_pairs),
            "secondary_views_x1000": {view: {name: round(1000 * score, 3) for name, score in scores.items()} for view, scores in self.views.items()},
            "same_gender_share": {name: round(share, 4) for name, share in self.shares.items()},
            "incremental_value_x1000": [
                {
                    "pair": item.pair,
                    "against": item.other,
                    "mean": round(1000 * item.mean, 3),
                    "days_ahead": item.days_ahead,
                    "daily": [round(1000 * day, 3) for day in item.daily],
                }
                for item in self.comparisons
            ],
        }


def evaluate(observed: Observed, training_days: int = TRAINING_DAYS, test_days: int = TEST_DAYS) -> Result:
    """Fit on the training days, forecast each test day, and score every forecast on the pairs eligible on both days."""
    if observed.days < training_days + test_days:
        raise ValueError(f"the records cover {observed.days} days, fewer than the {training_days} + {test_days} the rules fix")
    days = training_days + test_days
    met, eligible = observed.met[:days], observed.eligible[:days]
    found = forecasts(met, layout=observed.layout, eligible=eligible, training_days=training_days)
    today, yesterday = met[training_days:], met[training_days - 1 : -1]
    scored = eligible[training_days:] & eligible[training_days - 1 : -1]
    scores = {name: brier(chance, today, scored) for name, chance in found.items()}
    returns = {name: return_error(chance, today, yesterday & scored) for name, chance in found.items()}
    comparisons = []
    for pair, other in product(WITH_PAIRS, WITHOUT_PAIRS):
        daily = [
            _day_error(found[other][day], today[day], mask) - _day_error(found[pair][day], today[day], mask)
            for day, mask in enumerate(scored)
            if mask.any()
        ]
        comparisons.append(Comparison(pair, other, tuple(daily), float(np.mean(daily)) if daily else np.nan))
    repeat = float((today & yesterday & scored).sum() / (yesterday & scored).sum()) if (yesterday & scored).any() else np.nan

    # Secondary checks named in the plan: how each forecast does where a tie has to appear, and where one repeats.
    before = eligible[training_days - 2 : -2] & met[training_days - 2 : -2]
    views = {
        "pairs with no contact yesterday": {name: brier(chance, today, scored & ~yesterday) for name, chance in found.items()},
        "pairs recorded on both preceding days": {name: brier(chance, today, scored & yesterday & before) for name, chance in found.items()},
    }
    same = observed.layout.group[observed.layout.left] == observed.layout.group[observed.layout.right]
    recorded = today & scored
    shares = {"observed": float((recorded & same).sum() / recorded.sum()) if recorded.any() else np.nan}
    for name, chance in found.items():
        weight = np.where(scored, chance, 0.0)
        shares[name] = float(weight[:, same].sum() / weight.sum()) if weight.sum() else np.nan
    return Result(
        scores,
        returns,
        tuple(comparisons),
        int(sum(mask.any() for mask in scored)),
        tuple(int(mask.sum()) for mask in scored),
        repeat,
        views,
        shares,
    )


def report(observed: Observed, result: Result) -> None:
    """Print the description and the score, naming what was left out and what the score covers."""
    print(
        f"  people {len(observed.people)}, days {observed.days}, coverage from {observed.coverage_rule}"
        + ("" if observed.signal_floor is None else f", signal at least {observed.signal_floor}")
    )
    for reason, number in observed.excluded.items():
        print(f"    excluded, {reason}: {number}")
    print(f"    covered person-days {int(observed.covered.sum())}, of them with no contact {int(observed.alone().sum())}")
    print(f"    eligible pair-days {int(observed.eligible.sum())}, recorded {int((observed.met & observed.eligible).sum())}")
    print(f"  scored {result.scored_days} of {TEST_DAYS} test days, pairs a day {result.scored_pairs}")
    print(f"  pairs that met again the next day, among those scored: {result.repeat_rate:.1%}")
    print("  Brier score x 1,000, lower is better:")
    for name in NAMES:
        if name in result.scores:
            print(f"    {name:22s} {1000 * result.scores[name]:8.3f}   return-fraction error {result.returns[name]:.3f}")
    print("  Secondary checks, Brier score x 1,000 on part of the pairs:")
    for view, scores in result.views.items():
        best = min(scores, key=lambda name: scores[name] if np.isfinite(scores[name]) else np.inf)
        print(
            f"    {view:38s} "
            + "  ".join(f"{name} {1000 * scores[name]:.3f}" for name in ("group rates", "fitted activity", "persistence", "pair history"))
            + f"   lowest: {best}"
        )
    print(
        f"  Share of contacts within a gender: observed {result.shares['observed']:.3f}, "
        + ", ".join(f"{name} {result.shares[name]:.3f}" for name in ("group rates", "fitted activity", "pair history"))
    )
    print("  Each pair forecast less one that does not use pair identity, x 1,000. Positive favors the pair forecast.")
    for item in result.comparisons:
        print(f"    {item.pair:12s} vs {item.other:22s} mean {1000 * item.mean:+8.3f}   ahead on {item.days_ahead} of {len(item.daily)} days")


def main(argv: list[str] | None = None) -> None:
    """Score the forecasts on a copy of the release, under the primary rule and its sensitivities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proximity", type=Path, required=True, help="A copy of bt_symmetric.csv. Keep it outside this repository.")
    parser.add_argument("--genders", type=Path, required=True, help="A copy of genders.csv. Keep it outside this repository.")
    parser.add_argument("--version", default="figshare 7267433 v1", help="The version the copies come from.")
    parser.add_argument("--license", default="none stated on the record", help="The terms of the copies, verified for this source alone.")
    parser.add_argument("--manifest", type=Path, help="Write the run manifest here as JSON. It must be outside this repository.")
    args = parser.parse_args(argv)

    scans = read_proximity(args.proximity)
    genders = read_genders(args.genders)
    digest = hashlib.sha256(args.proximity.read_bytes()).hexdigest()
    print(f"{scans.day.size} scan rows from {args.proximity.name}, sha256 {digest[:12]}")
    readings = {}
    for rule, floor in ((ANY_SCAN, None), (WITHOUT_CONTACTS, None), (ANY_SCAN, STRICT_SIGNAL)):
        title = (
            "primary rule"
            if (rule, floor) == (ANY_SCAN, None)
            else f"sensitivity: {rule}"
            if floor is None
            else f"sensitivity: signal at least {floor}"
        )
        print(f"\n{title}")
        observed = observe(scans, genders, rule, floor)
        result = evaluate(observed)
        report(observed, result)
        readings[title] = {"observed": observed.counts(), "result": result.table()}

    if args.manifest:
        destination = outside_repository(args.manifest)
        sources = [
            {"file": args.proximity.name, "version": args.version, "license": args.license, "sha256": digest},
            {
                "file": args.genders.name,
                "version": args.version,
                "license": args.license,
                "sha256": hashlib.sha256(args.genders.read_bytes()).hexdigest(),
            },
        ]
        written = manifest(
            {
                "study": "Copenhagen Networks Study interaction data",
                "sources": sources,
                "rules": {"training_days": TRAINING_DAYS, "test_days": TEST_DAYS, "strict_signal": STRICT_SIGNAL},
                "readings": readings,
            }
        )
        destination.write_text(json.dumps(written, indent=2, sort_keys=True))
        print(f"\nmanifest written to {destination}")


if __name__ == "__main__":
    main()
