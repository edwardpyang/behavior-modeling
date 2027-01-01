"""Can records of a campaign tell whether people need several exposures, one, or lose interest? Everything here is made up."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from socialsim import Campaign, ExposureTable, SparseNetwork, exposure_table, fit_trend, repeated_response, rng
from socialsim.arrays import Array
from socialsim.repeat import repeat

PEOPLE, DAYS, STARTERS = 20_000, 28, 20
CONTACTS, PERSISTENCE = 4.0, 0.5  # Contacts a day of an average person, and how often pairs repeat the day before.
CIRCLES, WITHIN = 2, 9.0  # Two equal circles of people, and how much likelier two of the same circle are to meet.
LEVELS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])  # Five equally common levels of activity.
CAMPAIGNS = 5  # Campaigns with other first cases and contacts, and with the same response.
TRENDS = {"lose interest": -0.5, "one is enough": 0.0, "need several": 0.5}
REACHED = 1_000  # People who take up one campaign, on average.
TUNING, STEPS, TOLERANCE = 12, 25, 0.01
NORMAL = 1.959964
ONE, ALIKE, SPLIT, FULL = "one campaign", "alike", "by activity", "by activity and circle"


class People(NamedTuple):
    """Who meets whom, and each person's level of activity and circle, [N]."""

    network: SparseNetwork
    level: Array
    circle: Array


@dataclass(frozen=True)
class Condition:
    """How the world or its records differ from what the fit assumes.

    ``willing`` makes each person's willingness from random numbers and activity. ``ads`` is the chance of one a day.
    """

    attention: float = 1.0
    recorded: float = 1.0
    ads: float = 0.0
    willing: str = "equal"

    def willingness(self, people: People, generator: np.random.Generator) -> Array | None:
        """Return the willingness of each person, [N], with an average of 1."""
        if self.willing == "equal":
            return None
        if self.willing == "varies":  # As spread out as an exponential distribution.
            return generator.gamma(1, 1, people.level.size)
        weight = LEVELS[people.level] ** 0.5 if self.willing == "active" else np.array([0.5, 1.5])[people.circle]
        willingness: Array = weight / weight.mean()
        return willingness


CONDITIONS = {
    "as the fit assumes": Condition(),
    "half of contacts are not noticed": Condition(attention=0.5),
    "half of contacts are not recorded": Condition(recorded=0.5),
    "ads that are not recorded": Condition(ads=0.02),
    "willingness varies": Condition(willing="varies"),
    "active people are more willing": Condition(willing="active"),
    "one circle is more willing": Condition(willing="circle"),
}


def town() -> People:
    """Return the people. Every circle has the same mix of activity, and the average person has CONTACTS."""
    circle, level = np.divmod(np.random.default_rng(0).permutation(PEOPLE) % (CIRCLES * len(LEVELS)), len(LEVELS))
    activity = LEVELS[level]
    mixing = np.where(np.eye(CIRCLES, dtype=bool), WITHIN, 1)
    chance = CONTACTS * PEOPLE / activity.sum() ** 2 * mixing / mixing.mean()
    present = np.broadcast_to(np.ones((1, 1), bool), (DAYS, PEOPLE))
    network = SparseNetwork(("one", "other"), circle, present, chance, PERSISTENCE, activity=activity)
    return People(network, level, circle)


def make(people: People, condition: Condition, first: float, trend: float, generator: np.random.Generator) -> Campaign:
    """Return a campaign in this condition. The chance at the first exposure is for an average person."""
    return Campaign(
        people.network,
        repeated_response(first, trend),
        STARTERS,
        willingness=condition.willingness(people, generator),
        ads=np.full(DAYS, condition.ads) if condition.ads else None,
        attention=condition.attention,
        recorded=condition.recorded,
    )


class Setting(NamedTuple):
    """One world to study: a condition, a trend, and how many people each campaign reaches on average."""

    condition: str
    trend: str
    reached: int = REACHED


@dataclass(frozen=True)
class Tune:
    """Find the chance at the first exposure with which campaigns reach the wanted number of people."""

    settings: tuple[Setting, ...]

    def __call__(self, number: int) -> float:
        setting = self.settings[number]
        people = town()
        condition, trend = CONDITIONS[setting.condition], TRENDS[setting.trend]
        edges = [people.network.draw(rng.stream(1, turn, "tuning", "contacts")) for turn in range(TUNING)]
        low, high = np.log(1e-4), np.log(0.5)
        for _ in range(STEPS):
            middle = (low + high) / 2
            reached = []
            for turn, contacts in enumerate(edges):
                generator = rng.stream(1, turn, "tuning", "campaign")
                campaign = make(people, condition, float(np.exp(middle)), trend, generator)
                reached.append((campaign.spread(contacts, generator).taken >= 0).sum() - STARTERS)
            low, high = (low, middle) if np.mean(reached) > setting.reached else (middle, high)
            if high - low < TOLERANCE:
                break
        return float(np.exp((low + high) / 2))


class Found(NamedTuple):
    """What one repetition gives for one setting: people reached by each campaign, and the trend and error of each fit."""

    reached: list[int]
    fits: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class Study:
    """Work for one repetition: the same contacts for every setting, so settings are compared with the same luck."""

    settings: tuple[Setting, ...]
    first: tuple[float, ...]
    seed: int = 2
    people: People = field(default_factory=town)

    def __call__(self, number: int) -> list[Found]:
        people = self.people
        both = people.circle * len(LEVELS) + people.level
        edges = [people.network.draw(rng.stream(self.seed, number, "contacts", str(turn))) for turn in range(CAMPAIGNS)]
        found = []
        for setting, first in zip(self.settings, self.first, strict=True):
            tables: dict[str, list[ExposureTable]] = {ALIKE: [], SPLIT: [], FULL: []}
            reached = []
            for turn, contacts in enumerate(edges):
                generator = rng.stream(self.seed, number, "campaign", "|".join(map(str, (*setting, turn))))
                campaign = make(people, CONDITIONS[setting.condition], first, TRENDS[setting.trend], generator)
                drawn = campaign.spread(contacts, generator)
                reached.append(int((drawn.taken >= 0).sum()) - STARTERS)
                tables[ALIKE].append(exposure_table(drawn))
                tables[SPLIT].append(exposure_table(drawn, people.level, len(LEVELS)))
                tables[FULL].append(exposure_table(drawn, both, CIRCLES * len(LEVELS)))
            fits = {ONE: tuple(fit_trend(tables[ALIKE][0]))}
            fits |= {name: tuple(fit_trend(stack(tables[name]))) for name in (ALIKE, SPLIT, FULL)}
            found.append(Found(reached, fits))
        return found


def stack(tables: list[ExposureTable]) -> ExposureTable:
    """Put the kinds of people of several campaigns under each other, so that each campaign has levels of its own."""
    most = max(table.exposed.shape[1] for table in tables)

    def join(part: int) -> Array:
        return np.vstack([np.pad(table[part], ((0, 0), (0, most - table[part].shape[1]))) for table in tables])

    return ExposureTable(join(0), join(1))


class Verdicts(NamedTuple):
    """How a fit does over repetitions. ``error`` is that of ``average``. Shares are of all repetitions, failures included."""

    average: float
    error: float
    covers: float
    says: dict[str, float]
    failed: float


def judge(fits: Array, trend: float) -> Verdicts:
    """Summarize fits, [repetitions, 2]. The 95% interval decides: below 0, above 0, or neither."""
    estimate, half = fits[:, 0], NORMAL * fits[:, 1]
    fine = np.isfinite(estimate)
    says = {"lose interest": estimate + half < 0, "need several": estimate - half > 0}
    says["cannot tell"] = fine & ~says["lose interest"] & ~says["need several"]
    good = estimate[fine]
    return Verdicts(
        float(good.mean()) if good.size else np.nan,
        float(good.std(ddof=1) / good.size**0.5) if good.size > 1 else np.nan,
        float((np.abs(estimate - trend) <= half).mean()),
        {name: float(share.mean()) for name, share in says.items()},
        float(1 - fine.mean()),
    )


def run(settings: tuple[Setting, ...], repetitions: int, workers: int) -> dict[str, Any]:
    """Tune and repeat every setting, and return results ready for JSON."""
    first = repeat(Tune(settings), len(settings), workers)
    runs = repeat(Study(settings, tuple(first)), repetitions, workers)
    results = []
    for place, setting in enumerate(settings):
        mine = [run[place] for run in runs]
        reached = np.array([one.reached for one in mine])
        names = mine[0].fits
        verdicts = {name: judge(np.array([one.fits[name] for one in mine]), TRENDS[setting.trend])._asdict() for name in names}
        low, high = np.quantile(reached, (0.05, 0.95)).tolist()
        results.append(setting._asdict() | {"first": first[place], "average": float(reached.mean()), "middle": [low, high], "fits": verdicts})
    return {"repetitions": repetitions, "results": results}


def sizes() -> tuple[Setting, ...]:
    """Return settings in which only the number of people reached differs."""
    return tuple(Setting("as the fit assumes", trend, reached) for reached in (30, 100, 300, REACHED) for trend in TRENDS)


def conditions() -> tuple[Setting, ...]:
    """Return every condition with every trend."""
    return tuple(Setting(name, trend) for name in CONDITIONS for trend in TRENDS)


def show(found: dict[str, Any], fits: tuple[str, ...], write: Callable[[str], Any] = print) -> None:
    """Write one line for each setting and fit."""
    write(f"{found['repetitions']} repetitions")
    for one in found["results"]:
        for name in fits:
            fit = one["fits"][name]
            says = ", ".join(f"{verdict} {share:.0%}" for verdict, share in fit["says"].items())
            write(
                f"{one['condition']:36s}{one['trend']:15s}{one['average']:7.0f}  {name:24s}"
                f"{fit['average']:+.3f} ±{fit['error']:.3f}  covers {fit['covers']:4.0%}  {says}, failed {fit['failed']:.0%}"
            )


def main(argv: list[str] | None = None) -> None:
    """Run both parts of the study and print them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save", type=Path, help="Where to write the results as JSON.")
    args = parser.parse_args(argv)
    by_size = run(sizes(), args.repetitions, args.workers)
    print("How many people must a campaign reach?")
    show(by_size, (ONE, ALIKE))
    by_condition = run(conditions(), args.repetitions, args.workers)
    print(f"\nWhat if the world or the records are not as the fit assumes? {CAMPAIGNS} campaigns of about {REACHED} people.")
    show(by_condition, (ALIKE, SPLIT, FULL))
    if args.save:
        args.save.write_text(json.dumps({"sizes": by_size, "conditions": by_condition}, indent=1))


if __name__ == "__main__":
    main()
