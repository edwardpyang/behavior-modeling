"""Ask how long an infection takes to spread through a made-up population, and what daily case counts say about it.

The timing of infection is from a fit to published pairs in Guangdong, see ``research/presymptomatic``. The population, its
contacts, the risk of a contact and the reporting are MADE UP. The answers depend on all four.
"""

import argparse
import json
from collections.abc import Sequence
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
from socialsim.arrays import Generator
from socialsim.epidemic import NEVER
from socialsim.growth import early_growth
from socialsim.rng import stream

PEOPLE, DAYS = 2_000, 365
CONTACTS = 10.0  # Average contacts per person and day.
RISK = 0.035  # Chance that a contact infects on the most infectious day.
PERSISTENCE = 0.64
FRIENDS, FRIEND_CHANCE = 15, 0.5  # Lasting pairs: people whom one person meets this often. The rest are chance meetings.
FEW = 400  # People in the comparisons where every pair is different, which cost more.
# From the fit to 93 pairs, rounded: research/presymptomatic/README.md. It describes infections that happened.
COURSE = Course(incubation_mean=5.8, incubation_shape=3.65, peak=-1.7, sd=2.2, risk=RISK)
DELAY = (0.05, 0.15, 0.25, 0.2, 0.15, 0.1, 0.06, 0.04)  # From symptoms to report, 2.8 days on average.
SHARES = (0.1, 0.5)
MIDDLE = (50, 2.5, 97.5)


def crowd(people: int = PEOPLE, contacts: float = CONTACTS, persistence: float = 0.0, days: int = DAYS) -> Network:
    """Return people who are all alike and may meet anyone."""
    chance = np.array([[contacts / (people - 1)]])
    return Network(("all",), np.zeros(people, int), np.ones((days, people), bool), chance, persistence)


def lasting_pairs(people: int, contacts: float, friends: int, chance: float, generator: Generator) -> Network:
    """Return people who each meet about ``friends`` others with this chance every day, and anyone else by chance.

    Friendships are drawn at random and stay. Expected contacts are ``contacts`` a day for a person with an average number.
    """
    known = np.triu(generator.random((people, people)) < friends / (people - 1), 1)
    other = (contacts - friends * chance) / (people - 1 - friends)
    if not 0 <= other <= 1:
        raise ValueError("friends already account for more contacts than there are")
    half = np.where(known, chance, np.triu(np.full((people, people), other), 1))
    # Everyone is a group of one here, because a network states chances by group.
    names = tuple(map(str, range(people)))
    return Network(names, np.arange(people), np.ones((DAYS, people), bool), half + half.T)


class Outcome(NamedTuple):
    """What happened in one simulated epidemic."""

    days: tuple[float, ...]
    infected: float
    before_symptoms: float


def one(epidemic: Epidemic, name: str, seed: int, number: int) -> Outcome:
    """Draw one epidemic and describe it."""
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
    first of ``SHARES``. ``rate`` is the early daily growth and ``infects`` the early infections per case, both exact.
    """

    rate: float
    infects: float
    days: list[list[float]]
    never: list[float]
    infected: float
    infected_mcse: float
    before_symptoms: float

    @property
    def doubling(self) -> float:
        """Days in which cases double early on. Infinite if they do not grow."""
        return float(np.log(2) / self.rate) if self.rate > 0 else np.inf


def simulate(epidemic: Epidemic, name: str, repetitions: int, seed: int, workers: int = 1) -> Spread:
    """Draw many epidemics and summarize them."""
    task = partial(one, epidemic, name, seed)
    if workers == 1:
        found = [task(number) for number in range(repetitions)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(task, range(repetitions), chunksize=max(1, repetitions // (4 * workers))))
    days = np.array([row.days for row in found])
    took_off = np.isfinite(days[:, 0])
    size = np.array([row.infected for row in found])[took_off]
    before = np.array([row.before_symptoms for row in found])[took_off]
    early = epidemic.early()
    return Spread(
        early_growth(early),
        float(early.sum()),
        [np.percentile(column[np.isfinite(column)], MIDDLE).tolist() if np.isfinite(column).any() else [np.nan] * 3 for column in days.T],
        np.isnan(days).mean(0).tolist(),
        float(size.mean()) if len(size) else np.nan,
        float(size.std(ddof=1) / len(size) ** 0.5) if len(size) > 1 else np.nan,
        float(before.mean()) if len(before) else np.nan,
    )


def same_growth(epidemic: Epidemic, rate: float) -> Epidemic:
    """Raise or lower the risk of a contact until early growth is ``rate``."""

    def at(risk: float) -> Epidemic:
        return replace(epidemic, course=replace(epidemic.course, risk=risk))

    found = brentq(lambda risk: early_growth(at(risk).early()) - rate, 1e-3, 1, xtol=1e-6)
    return at(float(np.asarray(found)))


def how_long() -> dict[str, Epidemic]:
    """Return epidemics that differ in how they start and in how easily they spread."""
    base = Epidemic(crowd(), COURSE)
    cells = {f"{first} first": replace(base, first_cases=first) for first in (1, 3, 10)}
    for contacts in (6.0, 15.0):
        cells[f"10 first, {contacts:.0f} contacts a day"] = Epidemic(crowd(contacts=contacts), COURSE, 10)
    for people in (500, 20_000):
        cells[f"10 first, {people:,} people"] = Epidemic(crowd(people), COURSE, 10)
    for peak in (-3.0, 0.0):
        cells[f"10 first, peak {peak:+.0f} days from symptoms"] = Epidemic(crowd(), replace(COURSE, peak=peak), 10)
    return cells


def repeating() -> dict[str, Epidemic]:
    """Return epidemics that differ in whether people meet the same others. Each set has equal expected contacts."""
    cells = {}
    for contacts, risk in ((10.0, RISK), (4.0, RISK * 2.5)):
        course = replace(COURSE, risk=risk)
        kinds = {
            "new contacts": crowd(FEW, contacts),
            "repeat yesterday": crowd(FEW, contacts, PERSISTENCE),
            "lasting pairs": lasting_pairs(FEW, contacts, round(1.5 * contacts), FRIEND_CHANCE, stream(1, 0, "friends", str(contacts))),
            "the same people daily": lasting_pairs(FEW, contacts, round(contacts), 1 - 1e-6, stream(1, 0, "daily", str(contacts))),
        }
        base = Epidemic(kinds["new contacts"], course, 5)
        rate = early_growth(base.early())
        for name, network in kinds.items():
            epidemic = Epidemic(network, course, 5)
            cells[f"{contacts:.0f} a day, equal risk, {name}"] = epidemic
            if name != "new contacts":
                cells[f"{contacts:.0f} a day, equal growth, {name}"] = same_growth(epidemic, rate)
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
    # The same distribution, with everyone infected twice as late.
    slower = tuple(np.repeat(np.array(interval) / 2, 2).tolist())
    experiments = []
    for latest in (False, True):
        fit = GrowthFit(days=14, latest=True) if latest else GrowthFit()
        analyses = {"growth": Analysis(DailyGrowth(), fit)}
        if not latest:
            analyses["infections, right interval"] = Analysis(EarlyInfections(), InfectionsFit(interval, fit))
            analyses["infections, interval twice as long"] = Analysis(EarlyInfections(), InfectionsFit(slower, fit))
        chosen = {name: cell for name, cell in cells.items() if name.startswith("last") == latest}
        experiments.append(Experiment(chosen, analyses, repetitions, seed))
    return experiments


def show(rows: dict[str, Spread]) -> str:
    """Format summaries as text."""
    heads = "".join(f"   {f'days to {share:.0%}':21s} never" for share in SHARES)
    lines = [f"{'setting':46s} per case  doubling{heads}   infected       before symptoms"]
    for name, row in rows.items():
        text = f"{name:46s} {row.infects:8.2f} {row.doubling:8.1f}d"
        for (middle, low, high), never in zip(row.days, row.never, strict=True):
            text += f"   {f'{middle:.0f} ({low:.0f} to {high:.0f})':21s} {never:5.1%}"
        lines.append(f"{text}   {row.infected:.1%} ±{1.96 * row.infected_mcse:.1%}   {row.before_symptoms:.0%}")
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
    parts = {
        f"How long it takes. {PEOPLE:,} people with {CONTACTS:.0f} contacts a day unless stated.": how_long(),
        f"Meeting the same people. {FEW} people, 5 first cases.": repeating(),
        f"Isolation after symptoms. {PEOPLE:,} people, 10 first cases.": isolating(),
    }
    for title, cells in parts.items():
        # Large or varied populations cost more, so they get fewer repetitions.
        rows = {
            name: simulate(epidemic, name, max(2, args.repetitions // (5 if epidemic.network.group.size > PEOPLE else 1)), args.seed, args.workers)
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
