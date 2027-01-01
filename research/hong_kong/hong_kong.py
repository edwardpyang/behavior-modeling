"""Can contacts that people reported predict Hong Kong's wave of early 2022? First step: inputs, and a small calculation.

Inputs are measured, each with a range. What they are compared with comes from other studies and is never fitted.
"""

import argparse
import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from socialsim.arrays import Array, Generator
from socialsim.rng import stream

PEOPLE = 7_400_000
START, DAYS = date(2022, 1, 10), 203  # To July 31.
LEVELS = 20  # Of activity.
LAGS = 10  # Longest time from one infection to the next, in days.
PERIODS = (  # When people were asked. The first is the level that the others are compared with.
    (date(2022, 1, 7), date(2022, 1, 24)),
    (date(2022, 1, 25), date(2022, 2, 9)),
    (date(2022, 2, 10), date(2022, 2, 28)),
    (date(2022, 3, 1), date(2022, 3, 31)),
)
GROWTH = date(2022, 1, 31), date(2022, 2, 14)  # Infections on these days are in the cases of about six days later.
COUNTED, REPORTED = date(2022, 2, 14), (date(2021, 12, 31), date(2022, 2, 20))  # Infections up to a day are in the cases of these days.
SEEN: Mapping[str, tuple[float, float]] = {
    # Antibodies, 45% (41 to 48%), or up to 59% if a quarter of infected people made none. PMC9941049
    "infected by July": (0.41, 0.59),
    # About 1,400 people tested on a day: 10.76% and 1.25%, with binomial intervals. https://doi.org/10.1080/22221751.2022.2060137
    "positive on March 7": (0.092, 0.125),
    "positive on March 22": (0.007, 0.020),
}
VERSIONS = ("alike, contacts unchanged", "alike, contacts as reported", "uneven, contacts unchanged", "uneven, contacts as reported")


@dataclass(frozen=True)
class Contacts:
    """Contacts that people reported. ``day``: of each answer, [A]. ``person``: who gave it, [A]. ``number``: contacts that day, [A]."""

    day: Array
    person: Array
    number: Array

    def between(self, period: tuple[date, date]) -> "Contacts":
        """Keep the answers of a period."""
        kept = (self.day >= np.datetime64(period[0])) & (self.day <= np.datetime64(period[1]))
        return Contacts(self.day[kept], self.person[kept], self.number[kept])

    def totals(self) -> tuple[Array, Array]:
        """Return the sum of each person's contacts and the number of their answers, both [P]."""
        _, place = np.unique(self.person, return_inverse=True)
        return np.bincount(place, self.number), np.bincount(place)

    def means(self, generator: Generator, draws: int) -> Array:
        """Return average contacts a day if people had been chosen again at random, [R]. Both answers of a person go together."""
        total, answers = self.totals()
        chosen = generator.integers(total.size, size=(draws, total.size))
        again: Array = total[chosen].sum(1) / answers[chosen].sum(1)
        return again

    def lasting(self, generator: Generator, draws: int) -> Array:
        """Return how far people differ in a way that lasts from one of their days to the other, [R], resampled as in ``means``.

        It is the standard deviation between people as a part of the mean. Chance on a single day does not count, because
        it is not shared by two days.
        """
        order = np.lexsort((self.day, self.person))
        person, number = self.person[order], self.number[order]
        first = np.flatnonzero(person[1:] == person[:-1])
        pairs = np.stack([number[first], number[first + 1]])
        found = []
        for _ in range(draws):
            one, other = pairs[:, generator.integers(pairs.shape[1], size=pairs.shape[1])]
            found.append(max(np.cov(one, other)[0, 1], 0) ** 0.5 / (one.mean() * other.mean()) ** 0.5)
        return np.array(found)


@dataclass(frozen=True)
class Inputs:
    """One value of each input for every draw, [R].

    ``cases``: reported by February 20, the same for all. ``growth``: of infections a day, on the logarithm. ``gap``:
    average days from one infection to the next. ``protected``: share who cannot be infected. ``reported``: share of
    infections reported by February 20. ``differ``: standard deviation of activity as a part of its mean. ``after``,
    ``long``, ``found``: when a test turns positive, for how many days, and the chance that it does. ``contacts``: on each
    day against the start of the year, [R, D].
    """

    cases: float
    growth: Array
    gap: Array
    protected: Array
    reported: Array
    differ: Array
    after: Array
    long: Array
    found: Array
    contacts: Array


@dataclass(frozen=True)
class Wave:
    """New infections as a share of everyone, and the share who test positive, both [R, D]."""

    infected: Array
    positive: Array

    def on(self, day: date) -> Array:
        """Return the share who test positive on a day, [R]."""
        found: Array = self.positive[:, _place(day)]
        return found

    def outcomes(self) -> dict[str, Array]:
        """Return what ``SEEN`` names, [R] each."""
        return {
            "infected by July": self.infected.sum(1),
            "positive on March 7": self.on(date(2022, 3, 7)),
            "positive on March 22": self.on(date(2022, 3, 22)),
        }


def _place(day: date) -> int:
    return (day - START).days


def draw_inputs(contacts: Contacts, cases: Mapping[date, float], generator: Generator, draws: int) -> Inputs:
    """Draw every input from its range. Ranges that are not from data are stated in the report."""
    uniform: Callable[[float, float], Array] = partial(generator.uniform, size=draws)
    asked = np.stack([contacts.between(period).means(generator, draws) for period in PERIODS], 1)
    level = asked / asked[:, :1]
    # Answers from April to July cannot be used. Contacts then lie anywhere between those of March and of January.
    later = level[:, -1] + uniform(0, 1) * (1 - level[:, -1])
    middle = [_place(start) + (end - start).days / 2 for start, end in PERIODS]
    path = [np.interp(np.arange(DAYS), [*middle, _place(date(2022, 4, 30))], [*row, last]) for row, last in zip(level, later, strict=True)]
    return Inputs(
        cases=sum(number for day, number in cases.items() if REPORTED[0] <= day <= REPORTED[1]),
        growth=uniform(0.13, 0.28),
        gap=uniform(2.3, 3.5),
        protected=uniform(0.02, 0.2),
        reported=uniform(0.1, 0.5),
        differ=contacts.between((PERIODS[0][0], PERIODS[-1][1])).lasting(generator, draws),
        after=uniform(1, 3),
        long=uniform(5, 9),
        found=uniform(0.65, 0.85),
        contacts=np.array(path),
    )


def activity(differ: Array) -> Array:
    """Return levels of activity that equal parts of the people have, [R, K], with mean 1. They follow a gamma distribution."""
    shape = 1 / np.maximum(differ, 1e-3)[:, None] ** 2
    middle = (np.arange(LEVELS) + 0.5) / LEVELS
    level: Array = stats.gamma.ppf(middle, shape) / shape
    return level / level.mean(1, keepdims=True)


def delays(gap: Array) -> Array:
    """Return the chance of each time from one infection to the next, 1 to LAGS days, [R, LAGS]. Its spread is half its mean."""
    shape = 4.0
    passed = stats.gamma.cdf(np.arange(LAGS + 1)[None] + 0.5, shape, scale=gap[:, None] / shape)
    passed[:, 0] = 0
    chance = np.diff(passed)
    found: Array = chance / chance.sum(1, keepdims=True)
    return found


def spread(force: Array, start: Array, inputs: Inputs, contacts: Array, level: Array, days: int, depletes: bool = True) -> Array:
    """Return new infections by day and level of activity as a share of everyone in it, [R, days, K].

    ``force``, [R], is the number that a case infects at the start, and ``start``, [R], the share infected on each day
    before it. People meet in proportion to activity, and change all contacts by ``contacts``, [R, D].
    """
    delay, weight = delays(inputs.gap), level / (level**2).mean(1, keepdims=True)
    left = np.repeat(1 - inputs.protected[:, None], level.shape[1], 1)
    open_to = left.copy()
    past = np.repeat(start[:, None], LAGS, 1)  # Activity of new cases by day, latest first.
    found = np.empty((len(force), days, level.shape[1]))
    for day in range(days):
        pressure = (force * contacts[:, day] * (past * delay).sum(1) / open_to[:, 0])[:, None] * weight
        new = (left if depletes else open_to) * (-np.expm1(-pressure) if depletes else pressure)
        if depletes:
            left = left - new
        found[:, day] = new
        past = np.concatenate([(new * level).mean(1, keepdims=True), past[:, :-1]], 1)
    return found


def small_wave(inputs: Inputs, uneven: bool, changing: bool) -> Wave:
    """Work out one wave for each draw, from early growth alone.

    What a case infects is set so that infections grow as they should between the days of ``GROWTH``, and the start so that
    the right number has been infected by ``COUNTED``. Nothing later is used.
    """
    level = activity(inputs.differ) if uneven else np.ones((len(inputs.gap), 1))
    contacts = inputs.contacts if changing else np.ones_like(inputs.contacts)
    first, last = (_place(day) for day in GROWTH)
    low, high, one = np.full(len(level), 0.05), np.full(len(level), 20.0), np.ones(len(level))
    target, early = inputs.cases / PEOPLE / inputs.reported, _place(COUNTED) + 1
    for _ in range(40):
        force = (low * high) ** 0.5
        # While few are infected, infections are in proportion to the start. Then see how those already infected slow it down.
        start = target / spread(force, one, inputs, contacts, level, early, depletes=False).mean(2).sum(1)
        new = spread(force, start, inputs, contacts, level, early).mean(2)
        fast = np.log(new[:, last] / new[:, first]) / (last - first) > inputs.growth
        low, high = np.where(fast, low, force), np.where(fast, force, high)
    infected = spread(force, start, inputs, contacts, level, DAYS).mean(2)
    return Wave(infected, positive_share(infected, inputs))


def positive_share(infected: Array, inputs: Inputs) -> Array:
    """Return the share of everyone who would test positive on each day, [R, D]."""
    ago = np.arange(1, 14)
    # The part of each day, counted from infection, on which a test can be positive.
    begin, end = inputs.after[:, None], (inputs.after + inputs.long)[:, None]
    part = np.clip(np.minimum(ago + 0.5, end) - np.maximum(ago - 0.5, begin), 0, 1) * inputs.found[:, None]
    found = np.zeros_like(infected)
    for place, days in enumerate(ago):
        found[:, days:] += part[:, [place]] * infected[:, :-days]
    return found


def verdict(predicted: Array, seen: tuple[float, float]) -> tuple[float, float, bool]:
    """Return the middle 95% of predictions, and whether it overlaps with what was seen."""
    low, high = (float(value) for value in np.percentile(predicted, (2.5, 97.5)))
    return low, high, low <= seen[1] and high >= seen[0]


def growth_by_window(cases: Mapping[date, float]) -> dict[tuple[date, date], float]:
    """Return growth of reported cases on the logarithm, by least squares, for windows before rapid tests were counted."""
    found = {}
    for first, days in ((date(2022, 1, 23), 21), (date(2022, 1, 30), 21), (date(2022, 2, 6), 14)):
        day = np.arange(days + 1)
        number = np.log([cases[first + timedelta(int(step))] for step in day])
        found[first, first + timedelta(days)] = float(np.polyfit(day, number, 1)[0])
    return found


def known(inputs: Inputs, *names: str) -> Inputs:
    """Return the inputs as if these were known, at the middle of their range."""
    middle: dict[str, Any] = {name: np.broadcast_to(np.median(getattr(inputs, name), 0), getattr(inputs, name).shape) for name in names}
    return replace(inputs, **middle)


def told_apart(waves: Sequence[Wave], generator: Generator, tries: int = 400) -> Array:
    """Return how often the rules reject each version, [V], if each version were the truth, [V, V].

    One draw of the true version stands for what is seen, with intervals as wide as the real ones. A version is rejected
    if any of its three ranges lies outside.
    """
    outcomes = [wave.outcomes() for wave in waves]
    ranges = [{what: np.percentile(found[what], (2.5, 97.5)) for what in SEEN} for found in outcomes]
    half = {what: (high - low) / (high + low) for what, (low, high) in SEEN.items()}
    rejected = np.zeros((len(waves), len(waves)))
    for truth, found in enumerate(outcomes):
        for draw in generator.integers(len(found["infected by July"]), size=tries):
            for version, span in enumerate(ranges):
                value = {what: found[what][draw] for what in SEEN}
                missed = [span[w][0] > value[w] * (1 + half[w]) or span[w][1] < value[w] * (1 - half[w]) for w in SEEN]
                rejected[truth, version] += any(missed)
    return rejected / tries


def read_cases(folder: Path) -> dict[date, float]:
    """Read reported cases by day."""
    with (folder / "cases.csv").open() as file:
        return {date.fromisoformat(row["Date"]): float(row["numcases"] or 0) for row in csv.DictReader(file)}


def read_contacts(folder: Path) -> Contacts:
    """Read what ``export.py`` wrote."""
    with (folder / "contacts.csv").open() as file:
        rows = list(csv.DictReader(file))
    day, person, number = (np.array([row[name] for row in rows]) for name in ("date", "part_id_unique", "contact_number"))
    return Contacts(day.astype("datetime64[D]"), person, number.astype(float))


def main(arguments: list[str] | None = None) -> None:
    """Print the inputs and how the four versions do."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="tables from export.py, outside this repository")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args(arguments)
    contacts, cases, generator = read_contacts(options.folder), read_cases(options.folder), stream(options.seed, 0, "inputs")
    inputs = draw_inputs(contacts, cases, generator, options.draws)
    print("Contacts a day, and the middle 95% if people were chosen again")
    for period in PERIODS:
        part = contacts.between(period)
        total, answers = part.totals()
        again = _pair(part.means(generator, options.draws), ".1f")
        print(f"  {period[0]:%b %d} to {period[1]:%b %d}  {len(total):5d} people  {total.sum() / answers.sum():.1f} ({again})")
    print(f"Lasting difference between people: {np.median(inputs.differ):.2f} ({_pair(inputs.differ, '.2f')})")
    print(f"Cases by {REPORTED[1]:%b %d}: {inputs.cases:,.0f}. Growth a day by window:", end=" ")
    print(", ".join(f"{first:%b %d} to {last:%b %d} {rate:.2f}" for (first, last), rate in growth_by_window(cases).items()))
    print(f"\n{'The four versions':30s}" + "".join(f"{name:>24s}" for name in SEEN))
    print(f"{'seen':30s}" + "".join(f"{f'{low:.1%} to {high:.1%}':>24s}" for low, high in SEEN.values()))
    waves = [small_wave(inputs, uneven=place >= 2, changing=place % 2 == 1) for place in range(4)]
    for name, wave in zip(VERSIONS, waves, strict=True):
        print(f"{name:30s}" + "".join(_mark(wave.outcomes()[what], seen) for what, seen in SEEN.items()))
    print("! means that the ranges do not overlap.\n\nHow often the rules would reject each version, by which one is true")
    for name, row in zip(VERSIONS, told_apart(waves, generator), strict=True):
        print(f"{name:30s}" + "".join(f"{value:8.0%}" for value in row))
    print(f"\n{'Infected by July, if known':44s}{'width':>7s}{'uneven, as reported':>24s}{'alike, unchanged':>24s}")
    names = [field.name for field in fields(Inputs) if field.name != "cases"]
    for what in ([], *([name] for name in names), ["growth", "gap"], ["growth", "gap", "protected", "reported"], names):
        better, last = known(inputs, *what), "infected by July"
        full, plain = (small_wave(better, uneven=both, changing=both).outcomes()[last] for both in (True, False))
        width = np.subtract(*np.percentile(full, (97.5, 2.5)))
        print(f"{', '.join(what) or 'nothing more':44s}{width:7.0%}" + "".join(_mark(found, SEEN[last]) for found in (full, plain)))


def _mark(predicted: Array, seen: tuple[float, float]) -> str:
    low, high, passed = verdict(predicted, seen)
    return f"{f'{low:.1%} to {high:.1%} {chr(32) if passed else chr(33)}':>24s}"


def _pair(values: Array, style: str) -> str:
    low, high = np.percentile(values, (2.5, 97.5))
    return f"{low:{style}} to {high:{style}}"


if __name__ == "__main__":
    main()
