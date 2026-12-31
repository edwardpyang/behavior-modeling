"""Ask how far imperfect dates support a claim about infection before symptoms, for the Delta variant in Guangdong.

Published: Kang et al. (2022), Transmission dynamics and epidemiological characteristics of SARS-CoV-2 Delta variant
infections in Guangdong, China, May to June 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC8915401. Their pairs are at
https://github.com/XinHKU/Delta-variant (dataset/delta.csv), with no license, so they are not in this repository.
``--pairs`` reads them from a copy. Without it, this runs on a made-up outbreak.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from socialsim import (
    Analysis,
    AskedOfPairs,
    Dates,
    Experiment,
    MeanIncubation,
    PairCell,
    PairRecords,
    Pairs,
    Reversed,
    ShareBefore,
    fit_times,
    free_profile,
    joint_fit,
    rng,
    share_bounds,
    window_end,
    window_middle,
    window_start,
)
from socialsim.arrays import Array
from socialsim.onset import FittedTimes

PUBLISHED_SHARE, PUBLISHED_INTERVAL, PUBLISHED_INCUBATION = 0.731, (0.329, 0.914), 5.8
SHARE, INCUBATION = ShareBefore(), MeanIncubation()
METHODS = {"joint fit": joint_fit, "start": window_start, "middle": window_middle, "end": window_end}
# A location and a scale each. The last two lean to one side.
CURVES = {"normal": stats.norm, "logistic": stats.logistic, "early tail": stats.gumbel_l, "late tail": stats.gumbel_r}
# Close to what joint_fit finds in the published pairs, and to the lengths of their windows.
LIKE_GUANGDONG = Pairs(mean=-1.7, sd=2.2, incubation_mean=5.8, incubation_shape=3.65, pairs=93)
WINDOW = (0.44, *[0.56 / 9] * 9)
# Sizes of error to try. No source measures them.
ERRORS = {
    "nothing": Dates(WINDOW),
    "infector's day misremembered by 1 (sd)": Dates(WINDOW, recall=1),
    "infector's day misremembered by 2 (sd)": Dates(WINDOW, recall=2),
    "traced from 4 days before": Dates(WINDOW, traced_from=-4),
    "traced from 2 days before": Dates(WINDOW, traced_from=-2),
    "30% near day 0 written as day 0": Dates(WINDOW, heaped=0.3),
    "reversed pairs dropped": Dates(WINDOW, reversed=Reversed.DROPPED),
    "reversed pairs turned around": Dates(WINDOW, reversed=Reversed.TURNED),
    "outbreak growing 10% a day": Dates(WINDOW, followed=0.1),
    "outbreak growing 20% a day": Dates(WINDOW, followed=0.2),
}
LEAST = 20  # Pairs on each side of a cut between early and late ones.
TREND_SHUFFLES = 10_000
STARTS = ((0, 0), (-1.5, 0), (-3, 0.2))  # Mean and log sd from which to search, relative to the fit.
EXACT, CLOSE = 0.05, 1.0  # Standard errors by which a world may miss a fit, to give it exactly or nearly.
STAGES = (10, 12, 14, 17)  # Days after the first infector fell ill at which to look again.


@dataclass(frozen=True)
class Study:
    """Pairs, one row each: first and last day of the window and day of symptoms, after the infector's day.

    ``ill`` is the infector's own day of symptoms, after that of the first infector.
    """

    dates: Array
    ill: Array

    def records(self, seen: Array | None = None) -> PairRecords:
        """Return the records of all pairs, or of some."""
        return PairRecords.create(*(self.dates if seen is None else self.dates[seen]).T)

    def seen_by(self, day: int) -> Array:
        """Return the pairs in which both people had fallen ill by a day."""
        seen: Array = self.ill + np.maximum(self.dates[:, 2], 0) <= day
        return seen

    def events(self) -> Array:
        """Number the pairs that could come from one event: infectors who fell ill on one day, and equal windows.

        The published pairs do not say who infected whom, so this is a guess from their dates.
        """
        numbers: Array = np.unique(np.c_[self.ill, self.dates[:, :2]], axis=0, return_inverse=True)[1].ravel()
        return numbers


def read_pairs(path: Path) -> Study:
    """Read the published file, and keep the pairs that the authors used."""
    with path.open(newline="") as lines:
        rows = [row for row in csv.DictReader(lines) if row["serial"] == "1"]
    columns = ("expol1", "expou1", "onset_infectee1", "onset_infector1")
    days = np.array([[float(row[name]) for name in columns] for row in rows]).astype(int)
    return Study(days[:, :3] - days[:, 3:], days[:, 3] - days[:, 3].min())


def made_up_outbreak(seed: int, world: Pairs = LIKE_GUANGDONG) -> Study:
    """Draw pairs with no error except windows, from an outbreak that rises and falls."""
    generator = rng.stream(seed, 0, "made-up outbreak")
    ill = np.sort(np.minimum(np.floor(generator.gamma(6, 2, world.pairs)), 23)).astype(int)
    return Study(draw_dates(world, np.arange(len(ill)), generator), ill - ill[0])


def draw_dates(world: Pairs, event: Array, generator: np.random.Generator) -> Array:
    """Draw the dates of pairs. Pairs with one ``event`` number share the time of infection and the window."""
    order = np.argsort(event, kind="stable")
    number = np.unique(event[order], return_inverse=True)[1].ravel()
    events = int(number[-1]) + 1
    infected = (generator.random(events) + generator.normal(world.mean, world.sd, events))[number]
    onset = infected + generator.gamma(world.incubation_shape, world.incubation_mean / world.incubation_shape, len(event))
    dates = np.empty((len(event), 3), int)
    dates[order] = Dates(WINDOW).draw(np.floor(infected).astype(int), np.floor(onset).astype(int), number, generator)
    return dates


def answers(records: PairRecords) -> dict[str, dict[str, Any]]:
    """Return every method's answer to both questions, with 95% intervals."""
    found: dict[str, dict[str, Any]] = {}
    for name, method in METHODS.items():
        share, days = method(AskedOfPairs(records, SHARE)), method(AskedOfPairs(records, INCUBATION))
        found[name] = {"share": share.value, "interval": share.interval(), "incubation": days.value, "days interval": days.interval()}
    return found


def on_the_day(study: Study, world: Pairs) -> dict[str, float]:
    """Count the pairs known to be infected on the infector's day of symptoms, and compare them with the fit."""
    exact = study.dates[:, 0] == study.dates[:, 1]
    known = exact & (study.dates[:, 0] == 0)
    days = np.arange(*world.days())
    chance = float(world.expected(days).sum((0, 2))[days == 0][0] / world.pairs)
    largest = np.bincount(study.events()[known]).max() if known.any() else 0
    return {"known": int(known.sum()), "expected": float(exact.sum() * chance), "largest event": int(largest)}


def interval_by_group(study: Study, group: Array, repetitions: int, seed: int) -> dict[str, Any]:
    """Return a 95% interval for the share before symptoms that keeps groups of pairs whole, by resampling groups."""
    members = [np.flatnonzero(group == name) for name in np.unique(group)]
    found = np.empty(repetitions)
    for number in range(repetitions):
        chosen = rng.stream(seed, number, "groups").integers(0, len(members), len(members))
        found[number] = fit_times(study.records(np.concatenate([members[place] for place in chosen]))).share_before
    return {"groups": len(members), "interval": np.nanpercentile(found, [2.5, 97.5]).tolist(), "failed": int(np.isnan(found).sum())}


def shares_by_cut(study: Study, order: Array) -> Array:
    """Return the size of the first part and the share before symptoms in both parts, for each cut in the order of days, [cuts, 3].

    ``order`` lists the days on which infectors fell ill. A cut never divides a day, and leaves enough pairs on both sides.
    """
    rows = []
    for taken in range(1, len(order)):
        first = np.isin(study.ill, order[:taken])
        if min(first.sum(), (~first).sum()) >= LEAST:
            parts = [fit_times(study.records(part)).share_before for part in (first, ~first)]
            rows.append([first.sum(), *parts])
    return np.array(rows, float).reshape(-1, 3)


def shuffled_differences(study: Study, sizes: Array, seed: int, number: int) -> Array:
    """Shuffle whole days. Return the difference at the cut closest to each size, and then the largest at any cut."""
    order = rng.stream(seed, number, "early and late").permutation(np.unique(study.ill))
    cuts = shares_by_cut(study, order)
    change = cuts[:, 2] - cuts[:, 1]
    if not np.isfinite(change).any():
        return np.full(len(sizes) + 1, np.nan)
    closest = np.abs(cuts[:, 0] - sizes[:, None]).argmin(1)
    return np.r_[change[closest], np.nanmax(np.abs(change))]


def two_sided(found: float, shuffled: Array) -> float:
    """Return how often a shuffled value is at least as far from 0, among those that exist."""
    usable = shuffled[np.isfinite(shuffled)]
    return float((1 + (np.abs(usable) >= abs(found) - 1e-12).sum()) / (1 + len(usable)))


def early_and_late(study: Study, repetitions: int, seed: int, workers: int = 1) -> dict[str, Any]:
    """Compare pairs whose infector fell ill early with later ones, at every cut that leaves enough pairs on both sides.

    The p-values shuffle whole days on which infectors fell ill, so all pairs from one day count as one observation.
    ``any cut`` allows for having looked at every cut.
    """
    days = np.unique(study.ill)
    cuts = shares_by_cut(study, days)
    shuffle = partial(shuffled_differences, study, cuts[:, 0], seed)
    if workers == 1:
        shuffled = np.array([shuffle(number) for number in range(repetitions)])
    else:
        with ProcessPoolExecutor(workers) as pool:
            shuffled = np.array(list(pool.map(shuffle, range(repetitions), chunksize=10)))
    rows = []
    for place, (size, early, late) in enumerate(cuts):
        first_late = int(days[np.searchsorted(np.cumsum(np.unique(study.ill, return_counts=True)[1]), size) + 1])
        p = two_sided(late - early, shuffled[:, place]) if np.isfinite(late - early) else np.nan
        failed = int(np.isnan(shuffled[:, place]).sum())
        rows.append({"late from": first_late, "pairs": [int(size), len(study.ill) - int(size)], "share": [early, late], "p": p, "failed": failed})
    largest = float(np.nanmax(np.abs(cuts[:, 2] - cuts[:, 1])))
    return {"cuts": rows, "any cut": {"largest": largest, "p": two_sided(largest, shuffled[:, -1])}}


def trend(study: Study, seed: int) -> dict[str, dict[str, float]]:
    """Return the correlation of the infector's day with each way to place infection, and a p-value that shuffles whole days.

    No cut is needed. It says whether infection moved, and not what share came before symptoms.
    """
    days, place = np.unique(study.ill, return_inverse=True)
    generator = rng.stream(seed, 0, "trend")
    shuffled = np.array([generator.permutation(days)[place] for _ in range(TREND_SHUFFLES)])
    table = {}
    for name, infected in (("start", study.dates[:, 0]), ("middle", study.dates[:, :2].mean(1)), ("end", study.dates[:, 1])):
        apart = infected - infected.mean()

        def correlation(ill: Array, apart: Array = apart) -> Array:
            centered = ill - ill.mean(-1, keepdims=True)
            result: Array = centered @ apart / ((centered**2).sum(-1) * (apart**2).sum()) ** 0.5
            return result

        found = float(correlation(study.ill))
        table[name] = {"correlation": found, "p": two_sided(found, correlation(shuffled))}
    return table


def world_of(fit: FittedTimes, pairs: int) -> Pairs:
    """Return the world that a fit describes."""
    return Pairs(fit.mean, fit.sd, fit.incubation_mean, fit.incubation_shape, pairs)


class Behind(NamedTuple):
    """The world that comes closest to giving a fit once dates have an error.

    ``miss`` is the largest gap between the four fitted numbers and the real ones, in standard errors of the fit.
    """

    world: Pairs
    miss: float


def truth_behind(found: Pairs, spread: Array, dates: Dates) -> Behind:
    """Find the world in which these errors bring ``joint_fit`` closest to what it found.

    It matches all four numbers of the fit, not only the share. ``spread`` holds their standard errors.
    """
    target = np.array([found.mean, *np.log([found.sd, found.incubation_mean, found.incubation_shape])])

    def world(at: Array) -> Pairs:
        sd, mean, shape = np.exp(np.clip(at[1:], -4, 5)).tolist()
        return Pairs(float(at[0]), sd, mean, shape, found.pairs)

    def miss(at: Array) -> Array:
        try:
            cell = PairCell(world(at), dates)
            fit = fit_times(SHARE.tables(cell.recorded(), cell.groups).records)
        except ValueError:  # These times spread too widely to simulate.
            return np.full(4, 50.0)
        if not np.isfinite(fit.mean):
            return np.full(4, 50.0)
        gap: Array = np.array([fit.mean, *np.log([fit.sd, fit.incubation_mean, fit.incubation_shape])]) - target
        return gap / spread

    searches = []
    # Start again further from the fit only if the first search does not reach it.
    for move in STARTS:
        searches.append(least_squares(miss, target + [*move, 0, 0], diff_step=1e-3, max_nfev=15))
        if np.abs(searches[-1].fun).max() < EXACT:
            break
    best = min(searches, key=lambda search: search.cost)
    return Behind(world(best.x), float(np.abs(best.fun).max()))


def describe_truth(behind: Behind) -> str:
    """Say what is true behind a fit, if anything comes close enough to it."""
    if behind.miss >= CLOSE:
        return f"nothing close (off by {behind.miss:.1f} standard errors)"
    about = "" if behind.miss < EXACT else f"about, off by {behind.miss:.1f} standard errors: "
    return f"{about}{behind.world.share_before:.0%}, {behind.world.incubation_mean:.1f} days"


def error_table(world: Pairs) -> dict[str, dict[str, float]]:
    """Return what each method finds in unlimited records with each error, if this world is true."""
    table = {}
    for name, dates in ERRORS.items():
        cell = PairCell(world, dates)
        records = cell.recorded()
        table[name] = {method: Analysis(SHARE, use).recorded(records, cell.groups) for method, use in METHODS.items()}
        table[name]["incubation"] = Analysis(INCUBATION).recorded(records, cell.groups)
    return table


def follow(study: Study, draw: Callable[[np.random.Generator], Array], repetitions: int, seed: int) -> dict[str, dict[str, Any]]:
    """Compare what was known during the outbreak with what should have been seen.

    ``draw`` returns the dates of a simulated outbreak. It keeps the real days on which infectors fell ill, so this
    assumes nothing about growth.
    """

    def fitted(some: Study, day: int) -> list[float]:
        seen = some.seen_by(day)
        if seen.sum() < 2:
            return [float(seen.sum()), np.nan, np.nan]
        fit = fit_times(some.records(seen))
        return [float(seen.sum()), fit.share_before, fit.incubation_mean]

    end = int((study.ill + np.maximum(study.dates[:, 2], 0)).max())
    days = [*STAGES, end]
    real = np.array([fitted(study, day) for day in days])
    drawn = np.empty((repetitions, len(days), 3))
    for number in range(repetitions):
        some = Study(draw(rng.stream(seed, number, "follow")), study.ill)
        # By the last look, every simulated pair has been seen too.
        drawn[number] = [fitted(some, day) for day in [*STAGES, int(1e6)]]
    table = {}
    for place, day in enumerate(days):
        found: dict[str, Any] = {"pairs": int(real[place, 0]), "pairs expected": float(drawn[:, place, 0].mean())}
        for column, name in ((1, "share"), (2, "incubation")):
            change = drawn[:, place, column] - drawn[:, -1, column]
            found[name] = real[place, column]
            found[f"{name} change"] = real[place, column] - real[-1, column]
            found[f"{name} change expected"] = np.nanpercentile(change, [50, 2.5, 97.5]).tolist()
        found["failed"] = int(np.isnan(drawn[:, place, 1]).sum())
        table[str(day)] = found
    return table


def changing(study: Study, cut: float) -> Callable[[np.random.Generator], Array]:
    """Return a way to draw outbreaks in which pairs follow one fit before day ``cut`` and another from then on, in apparent events."""
    early = study.ill < cut
    parts = [(part, world_of(fit_times(study.records(part)), int(part.sum()))) for part in (early, ~early)]

    def draw(generator: np.random.Generator) -> Array:
        dates = np.empty_like(study.dates)
        for part, world in parts:
            dates[part] = draw_dates(world, study.events()[part], generator)
        return dates

    return draw


def coverage_study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: studies of 93 pairs, alone or in events that infected several people at once."""
    cells = {f"{size} from each event": PairCell(replace(LIKE_GUANGDONG, together=size), Dates(WINDOW)) for size in (1, 2, 4)}
    analyses = {
        f"{measure}, {name}": Analysis(question, use)
        for measure, question in (("share", SHARE), ("days", INCUBATION))
        for name, use in METHODS.items()
    }
    return Experiment(cells, analyses, repetitions, seed)


def without_repeats(study: Study) -> PairRecords:
    """Count pairs with the same dates on the calendar once."""
    return PairRecords.create(*np.unique(np.c_[study.dates, study.ill], axis=0)[:, :3].T)


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its tables and optionally save them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, help="A copy of the published dataset/delta.csv. Keep it outside this repository.")
    parser.add_argument("--repetitions", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the results and manifest here as JSON.")
    args = parser.parse_args(argv)

    study = read_pairs(args.pairs) if args.pairs else made_up_outbreak(args.seed)
    source = f"{args.pairs.name}, sha256 {hashlib.sha256(args.pairs.read_bytes()).hexdigest()[:12]}" if args.pairs else "MADE-UP pairs"
    records = study.records()
    total = int(records.count.sum())
    print(f"{total} pairs from {source}")

    low, high = share_bounds(records)
    print(f"Before symptoms, from the days alone: {low:.0%} to {high:.0%}")
    found = answers(records)
    for name, row in found.items():
        (a, b), (c, d) = row["interval"], row["days interval"]
        print(f"  {name:10s} {row['share']:.1%} ({a:.0%} to {b:.0%}), incubation {row['incubation']:.1f} days ({c:.1f} to {d:.1f})")
    curves = {name: fit_times(records, curve) for name, curve in CURVES.items()}
    print("By curve, share and log-likelihood: " + ", ".join(f"{n} {f.share_before:.1%} {f.log_likelihood:.1f}" for n, f in curves.items()))
    profile = free_profile(records)
    free = {"earlier days": profile.between(-99, -1), "day 0": profile.between(0, 0), "later days": profile.between(1, 99)}
    print(f"With no curve: {', '.join(f'{name} {share:.0%}' for name, share in free.items())}, log-likelihood {profile.log_likelihood:.1f}")
    world = world_of(curves["normal"], total)
    day = on_the_day(study, world)
    print(f"Known to be on day 0: {day['known']} pairs, expected {day['expected']:.1f}, and {day['largest event']} could be one event")
    early = [int((study.dates[:, 1] < start).sum()) for start in (-4, -2)]
    print(f"Certainly infected more than 4 days before: {early[0]} pairs; more than 2 days before: {early[1]}")
    once = without_repeats(study)
    print(f"Pairs with the same calendar dates counted once: {int(once.count.sum())} pairs, {fit_times(once).share_before:.1%}")
    groupings = {"apparent event": study.events(), "infector's day of symptoms": study.ill}
    grouped = {name: interval_by_group(study, group, args.repetitions, args.seed) for name, group in groupings.items()}
    for name, row in grouped.items():
        (a, b), failed = row["interval"], row["failed"]
        print(f"Interval if pairs are grouped by {name}: {a:.0%} to {b:.0%} ({row['groups']} groups, {failed} failed)")
    halves = early_and_late(study, args.repetitions, args.seed, args.workers)
    print("By the day on which infectors fell ill")
    for row in halves["cuts"]:
        (a, b), (c, d) = row["pairs"], row["share"]
        print(f"  late from day {row['late from']:2d}: {a} pairs {c:.0%}, {b} pairs {d:.0%}, p = {row['p']:.3f}, {row['failed']} failed")
    print(f"  allowing for the choice of cut: largest difference {halves['any cut']['largest']:.0%}, p = {halves['any cut']['p']:.3f}")
    moved = trend(study, args.seed)
    print("  correlation with infection: " + ", ".join(f"{n} of window {v['correlation']:+.2f} (p = {v['p']:.3f})" for n, v in moved.items()))
    print()

    print("If the fit is right, what each method would find in unlimited pairs, and what is true if the fit was fooled")
    table: dict[str, dict[str, Any]] = {name: dict(row) for name, row in error_table(world).items()}
    print(f"  {'error':40s}" + "".join(f"{name:>10s}" for name in METHODS) + "  incubation     truth behind the fit")
    for name, row in table.items():
        behind = truth_behind(world, np.diag(curves["normal"].covariance) ** 0.5, ERRORS[name])
        row["truth"] = {"share": behind.world.share_before, "incubation": behind.world.incubation_mean, "miss": behind.miss}
        print(f"  {name:40s}" + "".join(f"{row[method]:10.0%}" for method in METHODS) + f"{row['incubation']:10.1f}     {describe_truth(behind)}")

    print("\nAs the outbreak was followed: found, and change from the end with what the final fit expects (95% range)")
    outbreaks = {
        "one share, pairs infected one by one": lambda generator: draw_dates(world, np.arange(total), generator),
        "one share, pairs infected in apparent events": lambda generator: draw_dates(world, study.events(), generator),
        "a share that changed at the median day, in apparent events": changing(study, float(np.median(study.ill))),
    }
    course = {name: follow(study, draw, args.repetitions, args.seed) for name, draw in outbreaks.items()}
    for name, looks in course.items():
        print(f"  expected with {name}")
        for when, row in looks.items():
            text = ""
            for asked, form in (("share", ".0%"), ("incubation", ".1f")):
                middle, bottom, top = row[f"{asked} change expected"]
                text += (
                    f"  {asked} {row[asked]:{form}} {row[f'{asked} change']:+{form}}, expected {middle:+{form}} ({bottom:+{form}} to {top:+{form}})"
                )
            print(f"    day {when:>3s} {row['pairs']:3d} pairs (expected {row['pairs expected']:.0f}){text}  failed {row['failed']}")

    experiment = coverage_study(args.repetitions, args.seed)
    results = experiment.run(args.workers)
    print(f"\nSimulated studies of {LIKE_GUANGDONG.pairs} pairs\n{results.table()}")
    if args.output:
        saved = {
            "source": source,
            "bounds": [low, high],
            "answers": found,
            "free profile": free,
            "day 0": day,
            "grouped": grouped,
            "early and late": halves,
            "trend": moved,
            "curves": {name: [fit.share_before, fit.log_likelihood] for name, fit in curves.items()},
            "errors": table,
            "followed": course,
            "simulated": [row._asdict() for row in results.summary()],
            "manifest": results.manifest,
        }
        args.output.write_text(json.dumps(saved, indent=2, allow_nan=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
