"""Compare networks of made-up people with engines that know less about who meets whom.

Every number here is made up. The question is always the share of contacts within a group.
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.special import expit, gamma, logit, roots_genlaguerre

from socialsim import (
    AgentEngine,
    AggregateEngine,
    Analysis,
    Cell,
    Condition,
    Experiment,
    Fractions,
    Groups,
    Network,
    NetworkCell,
    Pipeline,
    Reporting,
    Results,
    SameGroupShare,
    World,
    standardized,
    summarize_edges,
)
from socialsim.arrays import Array, Generator
from socialsim.rng import stream

GROUPS = ("A", "B", "C", "D")
PER_GROUP, DAYS = 20, 14
WITHIN, BETWEEN = 0.12, 0.03  # Chance that two people meet on a day.
SHAPE = 0.5  # Of the weights for uneven activity. Their variance is 1 / SHAPE.
PERSISTENCE = 0.64
HABIT = 0.8
KEPT = 0.8  # Share of contacts recorded, or of days on which a person is seen, in the settings with loss.
SEED = 2026

HALVINGS = 60
MATCHED = 1e-9  # Largest relative difference between totals that count as equal.
NODES = 100


def even_network(persistence: float = 0.0, per_group: int = PER_GROUP) -> Network:
    """Return people who are always present and equally active."""
    size = len(GROUPS)
    chance = np.where(np.eye(size, dtype=bool), WITHIN, BETWEEN)
    return Network(GROUPS, np.repeat(np.arange(size), per_group), np.ones((DAYS, size * per_group), bool), chance, persistence)


def uneven_activity(people: int, shape: float, generator: Generator) -> Array:
    """Draw one weight per person with an average of one. A small ``shape`` makes a few people account for most contacts."""
    weights: Array = generator.gamma(shape, 1 / shape, people) + np.finfo(float).tiny
    return weights


def match_totals(network: Network, activity: Array) -> tuple[Network, list[tuple[str, str]]]:
    """Give people these weights and lower or raise each chance so that expected contacts stay as they are.

    Also return the pairs of groups in which no two people can meet, which have nothing to match. Everyone must be
    present every day. Chances of 0 and 1 stay as they are.
    """
    if not network.present.all() or network.activity is not None:
        raise ValueError("start from people who are always present and equally active")
    day = replace(network, present=network.present[:1])
    target = day.expected()[0]
    people = np.bincount(network.group, minlength=len(network.groups))
    possible = np.outer(people, people) - np.diag(people)
    base, effort = logit(network.probability), 2 * np.abs(np.log(activity)).max()
    low, high = base - effort, base + effort  # Even the most and the least active pair lie between these.
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        short = replace(day, probability=expit(middle), activity=activity).expected()[0] < target
        low, high = np.where(short, middle, low), np.where(short, high, middle)
    matched = replace(network, probability=expit((low + high) / 2), activity=activity)
    if not np.allclose(replace(matched, present=day.present).expected()[0], target, rtol=MATCHED, atol=0):
        raise ValueError("these weights are too uneven to match the totals")
    unmatched = [(network.groups[one], network.groups[other]) for one, other in zip(*np.nonzero(np.triu(possible == 0)), strict=True)]
    return matched, unmatched


def match_average(chance: Array, shape: float) -> Array:
    """Return the chances at weights of one that give these chances on average over new people with random weights."""
    node, weight = roots_genlaguerre(NODES, shape - 1)
    effort, weight = np.log(node / shape), weight / gamma(shape)
    base = logit(chance)
    low, high = base - 2 * np.abs(effort).max(), base + 2 * np.abs(effort).max()
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        average = np.einsum("a,b,...ab->...", weight, weight, expit(middle[..., None, None] + effort[:, None] + effort))
        low, high = np.where(average < chance, middle, low), np.where(average < chance, high, middle)
    matched: Array = expit((low + high) / 2)
    return matched


@dataclass(frozen=True)
class NewPeople:
    """A network whose people, and so their activity, are new in every repetition. Everything is recorded.

    ``typical`` gives the expected contacts, averaged over people. By default the chance at a weight of one is fixed
    in advance, so an active set of people has more contacts. With ``rematched`` the totals are matched again for each
    set of people, which hides that.
    """

    typical: Network
    shape: float = SHAPE
    rematched: bool = False

    @cached_property
    def _baseline(self) -> Array:
        return match_average(self.typical.probability, self.shape)

    @property
    def groups(self) -> Groups:
        """Names of the groups, the same on each side."""
        return Groups(self.typical.groups, self.typical.groups)

    def truth(self) -> Array:
        """Return expected contacts, averaged over people, [D, G, G]."""
        return self.typical.expected()

    def recorded(self) -> Array:
        """Return the same, because everything is recorded."""
        return self.truth()

    def draw(self, generator: Generator) -> Array:
        """Draw new people, then their contacts."""
        activity = uneven_activity(self.typical.group.size, self.shape, generator)
        people = match_totals(self.typical, activity)[0] if self.rematched else replace(self.typical, probability=self._baseline, activity=activity)
        return everyone_seen(people).draw(generator)


@dataclass(frozen=True)
class LastDayShare(SameGroupShare):
    """The same share on the last day only."""

    def tables(self, counts: Array, groups: Groups) -> Fractions:
        """Return contacts within a group and all contacts on the last day."""
        return super().tables(counts[-1:], groups)


def everyone_seen(network: Network, pipeline: Pipeline | None = None) -> NetworkCell:
    """Return a network in which nobody is ever missed."""
    return NetworkCell(network, np.ones(network.present.shape), pipeline or Pipeline())


def with_same_totals(network: Network) -> World:
    """Return independent or habitual events with the network's expected contacts, for the other engines."""
    ones = np.ones(len(network.groups))
    days = len(network.present)
    return World.create(network.groups, np.ones(days), ones, ones, affinity=network.expected(), zones=np.zeros(days, int))


def networks() -> dict[str, Network]:
    """Return one network per combination of activity and persistence, all with the same expected contacts."""
    even = even_network()
    activity = uneven_activity(even.group.size, SHAPE, stream(SEED, 0, "activity"))
    kinds = {"even": even, "uneven": match_totals(even, activity)[0]}
    return {f"network, {name}, persistence {h}": replace(kind, persistence=h) for (name, kind), h in product(kinds.items(), (0.0, PERSISTENCE))}


def engine_cells(pipeline: Pipeline) -> dict[str, Condition]:
    """Return every model with the same expected contacts and the same recording."""
    world = with_same_totals(even_network())
    cells: dict[str, Condition] = {"independent events": Cell(world, pipeline, AggregateEngine())}
    for side, (name, concentration), habit in product(("actor", "target"), {"even": np.inf, "uneven": SHAPE}.items(), (0.0, HABIT)):
        engine = AgentEngine(PER_GROUP, concentration, habit, "actor" if side == "actor" else "target")
        cells[f"repeat {side}s, {name}, habit {habit}"] = Cell(world, pipeline, engine)
    return cells | {name: everyone_seen(network, pipeline) for name, network in networks().items()}


def activity_cells() -> dict[str, Condition]:
    """Return networks that differ in who is active, and in whether the people are new each time."""
    known = networks()
    return {
        "even, no persistence": everyone_seen(known["network, even, persistence 0.0"]),
        "uneven, same people, no persistence": everyone_seen(known["network, uneven, persistence 0.0"]),
        "uneven, new people, totals matched each time": NewPeople(even_network(), rematched=True),
        "uneven, new people, baseline fixed in advance": NewPeople(even_network()),
        "even, persistence": everyone_seen(known[f"network, even, persistence {PERSISTENCE}"]),
        "uneven, same people, persistence": everyone_seen(known[f"network, uneven, persistence {PERSISTENCE}"]),
    }


def loss_cells() -> dict[str, Condition]:
    """Return one network whose contacts are lost in different ways, and a small one."""
    network, small = even_network(), even_network(per_group=3)
    everyone, few = np.ones(network.present.shape), np.ones(small.present.shape)
    gaps = everyone.copy()
    gaps[[3, 4, 9]] = 0
    unequal = np.where(network.group == 0, 0.4, 1.0) * everyone
    within = np.where(np.eye(len(GROUPS), dtype=bool), 0.5, 1.0)
    return {
        "complete": NetworkCell(network, everyone),
        f"each contact kept with chance {KEPT**2:.2f}": everyone_seen(network, Pipeline((Reporting(KEPT**2),))),
        f"each person seen with chance {KEPT}": NetworkCell(network, KEPT * everyone),
        "three whole days lost": NetworkCell(network, gaps),
        "group A seen with chance 0.4": NetworkCell(network, unequal),
        "half of contacts within groups lost": everyone_seen(network, Pipeline((Reporting(within),))),
        "12 people, complete": NetworkCell(small, few),
        "12 people, each contact kept with chance 0.16": everyone_seen(small, Pipeline((Reporting(0.16),))),
        "12 people, each person seen with chance 0.4": NetworkCell(small, 0.4 * few),
    }


class Row(NamedTuple):
    """How the naive interval did in one cell.

    ``bias`` is the mean estimate minus the truth and ``bias_recorded`` is the part that unlimited records would have,
    both on the logit scale. ``spread`` is how much estimates vary, over the error that the interval claims.
    ``excluded`` is the share of ``usable`` 95% intervals that miss the truth. ``failed`` counts repetitions with no
    estimate. Entries that end in ``mcse`` are simulation errors.
    """

    cell: str
    analysis: str
    truth: float
    recorded: float
    bias: float
    bias_mcse: float
    bias_recorded: float
    spread: float
    excluded: float
    excluded_mcse: float
    usable: int
    failed: int


def score(results: Results) -> list[Row]:
    """Score every cell. A nominal 95% interval should exclude the truth in 5% of repetitions."""
    rows, scale = [], SameGroupShare().scale
    for found in results.summary():
        estimates = results.estimates[found.cell, found.analysis]
        point, error = estimates[np.isfinite(estimates[:, 1])][:, :2].T
        excluded, usable = 1 - found.coverage, len(point)
        rows.append(
            Row(
                found.cell,
                found.analysis,
                found.truth,
                found.recorded,
                found.bias,
                found.bias_mcse,
                bias_recorded=scale.apply(found.recorded) - scale.apply(found.truth),
                spread=float(point.std(ddof=1) / (error**2).mean() ** 0.5) if usable > 1 else np.nan,
                excluded=excluded,
                excluded_mcse=float((excluded * (1 - excluded) / max(usable, 1)) ** 0.5),
                usable=usable,
                failed=found.failed,
            )
        )
    return rows


def show(rows: Sequence[Row]) -> str:
    """Format the scores as text, with 95% simulation error after bias and exclusion."""
    lines = [f"{'cell':46s} {'days':5s} truth  records  bias            of which recording  spread/error  excludes truth  usable  failed"]
    for row in rows:
        bias, excluded = f"{row.bias:+.3f} ±{1.96 * row.bias_mcse:.3f}", f"{row.excluded:.1%} ±{1.96 * row.excluded_mcse:.1%}"
        lasting = f"{round(row.bias_recorded, 3) + 0.0:+.3f}"
        lines.append(
            f"{row.cell:46s} {row.analysis:5s} {row.truth:.3f}  {row.recorded:.3f}    {bias:15s} {lasting:18s}  "
            f"{row.spread:12.2f}  {excluded:14s}  {row.usable:6d}  {row.failed:6d}"
        )
    return "\n".join(lines)


def compare(cells: Mapping[str, Condition], repetitions: int, workers: int, *, seed: int = 1, last_day: bool = False) -> list[Row]:
    """Repeat each cell and score the interval that takes contacts as independent."""
    analyses = {"all": Analysis(SameGroupShare(), standardized)}
    if last_day:
        analyses["last"] = Analysis(LastDayShare(), standardized)
    return score(Experiment(cells, analyses, repetitions, seed).run(workers))


class People(NamedTuple):
    """What only a network can say: how contacts are spread over people, and how many pairs meet again the next day.

    ``repeat_share`` pools contacts over all draws, so it can be compared with ``repeat_expected``, a ratio of expected
    counts. An average of the share in each draw is another number. ``empty`` counts draws with no contact that could
    be repeated. They add nothing to the pooled share, which is NaN if every draw is empty.
    """

    degree: float
    degree_spread: float
    repeat_share: float
    repeat_mcse: float
    repeat_expected: float
    empty: int


def pooled_ratio(part: Array, whole: Array) -> tuple[float, float]:
    """Return the ratio of two totals over independent draws, and its simulation error. NaN if there is nothing to divide by."""
    if not whole.sum() > 0:
        return np.nan, np.nan
    ratio = part.sum() / whole.sum()
    return float(ratio), float((part - ratio * whole).std(ddof=1) / whole.mean() / len(whole) ** 0.5)


def describe_people(network: Network, repetitions: int, seed: int = 1) -> People:
    """Summarize true contacts over many draws. The spread is between people, in their average daily contacts."""
    known, degrees, pairs = np.ones(len(network.present), bool), [], []
    for number in range(repetitions):
        edges = network.draw(stream(seed, number, "contacts", "people"))
        found = summarize_edges(edges, network.group, network.present, network.present, known)
        degrees.append(found["degree"].mean(0))
        pairs.append([found["returned"].sum(), found["prior"].sum()])
    returned, prior = np.array(pairs).T
    person = np.mean(degrees, 0)
    one, other = np.triu_indices(network.group.size, 1)
    odds = logit(network.probability[network.group[one], network.group[other]])
    chance = expit(odds if network.activity is None else odds + np.log(network.activity[one] * network.activity[other]))
    fresh = float((chance**2).sum() / chance.sum()) if chance.any() else np.nan
    again = network.persistence + (1 - network.persistence) * fresh
    return People(person.mean(), person.std(), *pooled_ratio(returned, prior), again, int((prior == 0).sum()))


def main(argv: list[str] | None = None) -> None:
    """Run every comparison and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=4_000)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    for title, pipeline in {"Everything recorded": Pipeline(), f"Each contact recorded with chance {KEPT}": Pipeline((Reporting(KEPT),))}.items():
        print(f"\nModels with the same expected contacts. {title}.")
        print(show(compare(engine_cells(pipeline), args.repetitions, args.workers, last_day=True)))
    print("\nWho is active, and whether the people are new in each repetition.")
    print(show(compare(activity_cells(), args.repetitions, args.workers)))
    print("\nWays to lose contacts.")
    print(show(compare(loss_cells(), args.repetitions, args.workers, last_day=True)))
    print("\nWhat only a network says. Daily contacts per person, their spread between people, and pairs that meet again the next day.")
    for name, network in networks().items():
        found = describe_people(network, max(2, args.repetitions // 10))
        again = f"{found.repeat_share:.1%} ±{1.96 * found.repeat_mcse:.1%}, expected {found.repeat_expected:.1%}, {found.empty} draws without any"
        print(f"{name:35s} degree {found.degree:.2f}, spread {found.degree_spread:.2f}, meet again {again}")


if __name__ == "__main__":
    main()
