"""Ask how long an infection takes to spread through a made-up population, and what daily case counts say about it.

The timing of infection is from a fit to published pairs in Guangdong, see ``research/presymptomatic``. The population, its
contacts, the risk of a contact and the reporting are MADE UP. The answers depend on all four.
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import brentq

from socialsim import (
    Analysis,
    Course,
    DailyGrowth,
    Dated,
    EarlyInfections,
    Epidemic,
    EpidemicCell,
    Experiment,
    GrowthFit,
    InfectionsFit,
    Network,
    Reports,
    days_to_reach,
)
from socialsim.arrays import Array, Generator
from socialsim.epidemic import NEVER
from socialsim.growth import early_growth
from socialsim.rng import stream

PEOPLE, DAYS = 2_000, 365
CONTACTS = 10.0  # Average contacts per person and day.
RISK = 0.035  # Chance that a contact infects on the most infectious day.
PERSISTENCE = 0.64
REGULARS = {10.0: 16, 4.0: 6}  # Friends of each person who meet on half of the days, by contacts a day.
HALF = 0.5
SETS = 10  # Random sets of friendships to average over.
SWAPS = 20  # Swaps for each friendship when drawing them.
FEW = 400  # People in the comparisons where every pair is different, which cost more.
# From the fit to 93 pairs, rounded: research/presymptomatic/README.md. It describes infections that happened.
COURSE = Course(incubation_mean=5.8, incubation_shape=3.65, peak=-1.7, sd=2.2, risk=RISK)
DELAY = (0.05, 0.15, 0.25, 0.2, 0.15, 0.1, 0.06, 0.04)  # From symptoms to report, 3.0 days on average.
SHARES = (0.1, 0.5)
MIDDLE = (50, 2.5, 97.5)


def crowd(people: int = PEOPLE, contacts: float = CONTACTS, persistence: float = 0.0, days: int = DAYS) -> Network:
    """Return people who are all alike and may meet anyone."""
    chance = np.array([[contacts / (people - 1)]])
    return Network(("all",), np.zeros(people, int), np.ones((days, people), bool), chance, persistence)


def equal_friends(people: int, friends: int, generator: Generator) -> Array:
    """Return who knows whom, [N, N], if everyone has exactly this even number of friends and they are otherwise random."""
    if friends % 2 or not 0 < friends < people:
        raise ValueError("everyone needs an even number of friends, below the number of people")
    # Start from a ring in which everyone knows their neighbors, and then let pairs of friends swap partners many times.
    person = np.arange(people)
    known = np.zeros((people, people), bool)
    for step in range(1, friends // 2 + 1):
        known[person, (person + step) % people] = known[(person + step) % people, person] = True
    ties = np.argwhere(np.triu(known)).tolist()
    for first, second in generator.integers(0, len(ties), (SWAPS * len(ties), 2)).tolist():
        (a, b), (c, d) = ties[first], ties[second][:: 1 if (first + second) % 2 else -1]
        if len({a, b, c, d}) == 4 and not known[a, d] and not known[c, b]:
            known[a, b] = known[b, a] = known[c, d] = known[d, c] = False
            known[a, d] = known[d, a] = known[c, b] = known[b, c] = True
            ties[first], ties[second] = [a, d], [c, b]
    return known


def random_friends(people: int, friends: int, generator: Generator) -> Array:
    """Return who knows whom, [N, N], if friendships fall on pairs at random.

    Their number is fixed, so that people have exactly this many friends on average. Some have many more than others.
    """
    left, right = np.triu_indices(people, 1)
    chosen = generator.choice(len(left), people * friends // 2, replace=False)
    known = np.zeros((people, people), bool)
    known[left[chosen], right[chosen]] = True
    both: Array = known | known.T
    return both


def lasting_pairs(known: Array, contacts: float, chance: float) -> Network:
    """Return people who meet each friend with this chance every day, and anyone else by chance.

    Expected contacts are ``contacts`` a day for a person with an average number of friends.
    """
    people, friends = len(known), known.sum(1).mean()
    other = (contacts - friends * chance) / (people - 1 - friends)
    if other < 0:
        raise ValueError("friends already account for more contacts than there are")
    chances = np.where(known, chance, other)
    np.fill_diagonal(chances, 0)
    # Everyone is a group of one here, because a network states chances by group.
    return Network(tuple(map(str, range(people))), np.arange(people), np.ones((DAYS, people), bool), chances)


class Outcome(NamedTuple):
    """What happened in one simulated epidemic."""

    days: tuple[float, ...]
    infected: float
    before_symptoms: float


def one(epidemics: Sequence[Epidemic], name: str, seed: int, number: int) -> Outcome:
    """Draw one epidemic, taking the sets of friendships in turn, and describe it."""
    epidemic = epidemics[number % len(epidemics)]
    drawn = epidemic.draw(stream(seed, number, "epidemic", name))
    reached = drawn.infected != NEVER
    later = drawn.infected > 0
    source = drawn.infector[later]
    before = drawn.infected[later] < drawn.symptoms[source]
    return Outcome(tuple(days_to_reach(drawn, share) for share in SHARES), float(reached.mean()), float(before.mean()) if later.any() else np.nan)


@dataclass(frozen=True)
class Spread:
    """How an infection spread over many simulated epidemics.

    ``days`` has the median and the ends of the middle 95% for each of ``SHARES``, among epidemics that got that far, and
    ``never`` the share that did not. ``infected`` is the average share infected in the end among those that reached the
    first of ``SHARES``, and ``infected_all`` among all. ``rate`` is the early daily growth and ``infects`` the early
    infections per case, both exact, and averages over sets of friendships if there are several. ``infected_mcse`` is
    the simulation error of ``infected``. ``sets`` has the lowest and highest infections per case and share infected of any set.
    """

    rate: float
    infects: float
    days: list[list[float]]
    never: list[float]
    infected: float
    infected_mcse: float
    infected_all: float
    before_symptoms: float
    sets: list[list[float]]

    @property
    def doubling(self) -> float:
        """Days in which cases double early on. Infinite if they do not grow."""
        return float(np.log(2) / self.rate) if self.rate > 0 else np.inf


def average_where(values: Array, counted: Array, unit: Array) -> tuple[float, float]:
    """Return the average of the values that are counted, and its simulation error. ``unit`` numbers independent units.

    Units differ in how many values count. The average is a ratio of two totals, and the error is that of this ratio,
    over all units, including those in which nothing counts.
    """
    total, number = np.bincount(unit, values * counted), np.bincount(unit, counted)
    if not number.sum():
        return np.nan, np.nan
    average = float(total.sum() / number.sum())
    if len(number) < 2:
        return average, np.nan
    return average, float((total - average * number).std(ddof=1) * len(number) ** 0.5 / number.sum())


def simulate(epidemics: Epidemic | Sequence[Epidemic], name: str, repetitions: int, seed: int, workers: int = 1) -> Spread:
    """Draw many epidemics and summarize them. Several epidemics are versions of one setting with other friendships."""
    versions = [epidemics] if isinstance(epidemics, Epidemic) else list(epidemics)
    early = [epidemic.early() for epidemic in versions]
    task = partial(one, versions, name, seed)
    if workers == 1:
        found = [task(number) for number in range(repetitions)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(task, range(repetitions), chunksize=max(1, repetitions // (4 * workers))))
    days = np.array([row.days for row in found])
    took_off = np.isfinite(days[:, 0])
    size, before = np.array([row.infected for row in found]), np.array([row.before_symptoms for row in found])[took_off]
    version = np.arange(repetitions) % len(versions)
    by_set = [size[took_off & (version == place)].mean() for place in range(len(versions)) if np.any(took_off & (version == place))]
    # Outbreaks among the same friends are not independent of each other, so then a whole set is one unit.
    infected, error = average_where(size, took_off, version if len(versions) > 1 else np.arange(repetitions))
    infects = [float(row.sum()) for row in early]
    return Spread(
        float(np.mean([early_growth(row) for row in early])),
        float(np.mean(infects)),
        [np.percentile(column[np.isfinite(column)], MIDDLE).tolist() if np.isfinite(column).any() else [np.nan] * 3 for column in days.T],
        np.isnan(days).mean(0).tolist(),
        infected,
        error,
        float(size.mean()),
        float(before.mean()) if len(before) else np.nan,
        [[min(infects), max(infects)], [float(min(by_set)), float(max(by_set))] if by_set else [np.nan] * 2],
    )


def with_risk(epidemic: Epidemic, goal: Callable[[Array], float], value: float) -> Epidemic:
    """Raise or lower the risk of a contact until ``goal`` of the early infections is ``value``."""

    def at(risk: float) -> Epidemic:
        return replace(epidemic, course=replace(epidemic.course, risk=risk))

    found = brentq(lambda risk: goal(at(risk).early()) - value, 1e-3, 1, xtol=1e-6)
    return at(float(np.asarray(found)))


def per_case(early: Array) -> float:
    """Return early infections per case."""
    return float(early.sum())


def how_long() -> dict[str, Epidemic]:
    """Return epidemics that differ in how they start and in how easily they spread."""
    base = Epidemic(crowd(), COURSE)
    cells = {f"{first} first": replace(base, first_cases=first) for first in (1, 3, 10)}
    for contacts in (6.0, 15.0):
        cells[f"10 first, {contacts:.0f} contacts a day"] = Epidemic(crowd(contacts=contacts), COURSE, 10)
    for people in (500, 20_000):
        cells[f"10 first, {people:,} people"] = Epidemic(crowd(people), COURSE, 10)
    for peak in (-3.0, 0.0):
        moved = Epidemic(crowd(), replace(COURSE, peak=peak), 10)
        cells[f"10 first, peak {peak:+.0f}, equal risk"] = moved
        cells[f"10 first, peak {peak:+.0f}, equal infections per case"] = with_risk(moved, per_case, per_case(base.early()))
    return cells


def repeating(sets: int = SETS) -> dict[str, list[Epidemic]]:
    """Return epidemics that differ in whether people meet the same others. Each group of settings has equal expected contacts.

    Where pairs last, each setting has several random sets of friendships.
    """
    cells: dict[str, list[Epidemic]] = {}
    for contacts, risk in ((10.0, RISK), (4.0, RISK * 2.5)):
        generators = [stream(1, number, "friends", str(contacts)) for number in range(sets)]
        kinds = {
            "new contacts": [crowd(FEW, contacts)],
            "repeat yesterday": [crowd(FEW, contacts, PERSISTENCE)],
            "regulars on half of days": [lasting_pairs(equal_friends(FEW, REGULARS[contacts], g), contacts, HALF) for g in generators],
            "the same people daily": [lasting_pairs(equal_friends(FEW, round(contacts), g), contacts, 1.0) for g in generators],
            "the same daily, uneven": [lasting_pairs(random_friends(FEW, round(contacts), g), contacts, 1.0) for g in generators],
        }
        rate = early_growth(Epidemic(kinds["new contacts"][0], replace(COURSE, risk=risk)).early())
        for name, networks in kinds.items():
            versions = [Epidemic(network, replace(COURSE, risk=risk), 5) for network in networks]
            cells[f"{contacts:.0f} a day, equal risk, {name}"] = versions
            if name != "new contacts":
                cells[f"{contacts:.0f} a day, equal growth, {name}"] = [with_risk(version, early_growth, rate) for version in versions]
    return cells


def isolating() -> dict[str, Epidemic]:
    """Return epidemics that differ in who stops meeting others after symptoms, and when."""
    cells = {"nobody": Epidemic(crowd(), COURSE, 10)}
    for share, delay in ((0.5, 2), (0.9, 3), (0.9, 1), (0.5, 0), (0.9, 0)):
        cells[f"{share:.0%} from day {delay}"] = Epidemic(crowd(), replace(COURSE, isolated=share, isolation_delay=delay), 10)
    return cells


def report_cells(people: int, days: int = 100) -> dict[str, EpidemicCell]:
    """Return one epidemic seen through different reports."""
    epidemic = Epidemic(crowd(people, days=days), COURSE, 10)
    rising = np.clip(0.1 + 0.3 * np.arange(days) / 40, 0, 0.4)
    kinds = {
        "every case at once": Reports(),
        "30% of cases, late": Reports(0.3, DELAY),
        "share rising from 10% to 40%": Reports(rising, DELAY),
        "last 14 days, by day of report": Reports(0.3, DELAY, until=100),
        "last 14 days, by day of symptoms": Reports(0.3, DELAY, Dated.SYMPTOMS, until=100),
    }
    return {f"{name}, {people:,}": EpidemicCell(epidemic, reports) for name, reports in kinds.items()}


def report_experiments(people: int, repetitions: int, seed: int) -> list[Experiment]:
    """Return the experiments on reports. The last days need another window, so they are an experiment of their own."""
    cells = report_cells(people)
    early = next(iter(cells.values())).epidemic.early().sum(0)
    interval = tuple((early / early.sum()).tolist())
    # Everyone infected twice as late: day 1 becomes day 2, day 2 becomes day 4, and nobody is infected in between.
    slower = tuple(np.ravel([np.zeros(len(interval)), interval], "F").tolist())
    experiments = []
    for latest in (False, True):
        fit = GrowthFit(days=14, latest=True) if latest else GrowthFit()
        analyses = {"growth": Analysis(DailyGrowth(), fit)}
        if not latest:
            analyses["infections, right interval"] = Analysis(EarlyInfections(), InfectionsFit(interval, fit))
            analyses["infections, interval twice as long"] = Analysis(EarlyInfections(), InfectionsFit(slower, fit))
        chosen = {name: cell for name, cell in cells.items() if name.startswith("last") == latest}
        # Every way of reporting then sees the same outbreaks.
        experiments.append(Experiment(chosen, analyses, repetitions, seed, common_random_numbers=True))
    return experiments


def show(rows: dict[str, Spread]) -> str:
    """Format summaries as text."""
    heads = "".join(f"   {f'days to {share:.0%}':21s} never" for share in SHARES)
    lines = [f"{'setting':46s} per case  doubling{heads}   infected       of all  before symptoms   lowest and highest set: per case, infected"]
    for name, row in rows.items():
        text = f"{name:46s} {row.infects:8.2f} {row.doubling:8.1f}d"
        for (middle, low, high), never in zip(row.days, row.never, strict=True):
            text += f"   {f'{middle:.0f} ({low:.0f} to {high:.0f})':21s} {never:5.1%}"
        (few, many), (small, large) = row.sets
        spread = f"   {few:.2f} to {many:.2f}, {small:.0%} to {large:.0%}" if many > few else ""
        lines.append(f"{text}   {row.infected:.1%} ±{1.96 * row.infected_mcse:.1%}   {row.infected_all:.1%}   {row.before_symptoms:.0%}{spread}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the study, print its tables and optionally save them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the results and manifests here as JSON.")
    args = parser.parse_args(argv)
    saved: dict[str, Any] = {}
    print("The population, contacts, risk and reporting are MADE UP. Only the timing of infection is from data.")
    parts: dict[str, Mapping[str, Epidemic | Sequence[Epidemic]]] = {
        f"How long it takes. {PEOPLE:,} people with {CONTACTS:.0f} contacts a day unless stated.": how_long(),
        f"Meeting the same people. {FEW} people, 5 first cases.": repeating(),
        f"Isolation after symptoms. {PEOPLE:,} people, 10 first cases.": isolating(),
    }
    for title, cells in parts.items():
        # Large or varied populations cost more, so they get fewer repetitions.
        rows = {
            name: simulate(epidemic, name, max(2, args.repetitions // (5 if "20,000" in name else 1)), args.seed, args.workers)
            for name, epidemic in cells.items()
        }
        print(f"\n{title}\n{show(rows)}")
        saved[title] = {name: row.__dict__ for name, row in rows.items()}
    for people, share in ((PEOPLE, 1), (100_000, 10)):
        for experiment in report_experiments(people, max(2, args.repetitions // share), args.seed):
            results = experiment.run(args.workers)
            print(f"\nWhat reports say, {people:,} people, {experiment.repetitions} epidemics\n{results.table()}")
            saved[f"reports {people} {'latest' if 'last' in next(iter(experiment.cells)) else 'first'}"] = {
                "rows": [row._asdict() for row in results.summary()],
                "manifest": results.manifest,
            }
    if args.output:
        args.output.write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
