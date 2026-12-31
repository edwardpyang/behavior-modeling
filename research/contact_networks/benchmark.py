"""Show which made-up worlds leave the same records of contacts, and which ones longer histories tell apart.

Every number here is made up. Fixed differences between pairs, and personal tastes for a group, exist only in this file.
"""

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple, Protocol

import numpy as np

from socialsim import AgentEngine, Pipeline, Reporting, World
from socialsim.arrays import Array, Generator
from socialsim.network import Network
from socialsim.network_metrics import SameGroupShare
from socialsim.network_observation import NetworkCell
from socialsim.rng import stream

SEED = 2026
FOCAL, MEMBERS, DAYS = 20, 10, 3  # People who are followed, and people in each of the two groups that they meet.
LOW, HIGH = 0.1, 0.9
PERSISTENCE, HABIT = 0.64, 0.8
HISTORIES = np.array(list(product((False, True), repeat=DAYS)))


def same_records() -> dict[str, NetworkCell]:
    """Return two networks with the same records and different contacts.

    In the first, people of group A meet half as often as in the second. In the second, half of their contacts go
    unrecorded.
    """
    cells = {}
    for name, chance, kept in (("A meets less", 0.2, 1.0), ("A is recorded less", 0.4, 0.5)):
        network = Network(("A", "B"), np.array([0, 0, 1]), np.ones((2, 3), bool), np.array([[chance, 0.3], [0.3, 0.3]]))
        cells[name] = NetworkCell(network, np.ones((2, 3)), Pipeline((Reporting(np.array([[kept, 1], [1, 1]])),)))
    return cells


def history_chances(chance: float, persistence: float) -> Array:
    """Return the chance of each of the eight three-day histories of one pair, by going through them all."""
    found = np.ones(len(HISTORIES))
    for row, history in enumerate(HISTORIES):
        for day, met in enumerate(history):
            today = chance if day == 0 else persistence * history[day - 1] + (1 - persistence) * chance
            found[row] *= today if met else 1 - today
    return found


class Chances(NamedTuple):
    """Chance of a contact on a day, after a contact the day before, after two, and of two members of a group in one day."""

    contact: float
    after_one: float
    after_two: float
    both: float


def summarize_histories(histories: Array, both: float) -> Chances:
    """Turn the chances of the eight histories into the chances of a contact today, given the days before."""
    first, second, third = HISTORIES.T
    one, two = histories[second].sum(), histories[first & second].sum()
    return Chances(histories[third].sum(), histories[second & third].sum() / one, histories[first & second & third].sum() / two, both)


class Reason(Protocol):
    """One reason why the same pairs can meet again."""

    def draw(self, generator: Generator) -> Array:
        """Return who met, [day, focal, member]. The first half of the members are one group."""
        ...


@dataclass(frozen=True)
class UnequalPairs:
    """Pairs with unequal chances, which can also repeat what they did.

    ``chance`` draws the fresh chance of each pair, [focal, member].
    """

    chance: Callable[[Generator], Array]
    persistence: float = 0.0

    def draw(self, generator: Generator) -> Array:
        """Return who met, [day, focal, member]."""
        chance = self.chance(generator)
        met = np.zeros((DAYS, *chance.shape), bool)
        for day in range(DAYS):
            kept = self.persistence if day else 0
            met[day] = generator.random(chance.shape) < kept * met[day - 1] + (1 - kept) * chance
        return met


@dataclass(frozen=True)
class PersistentPairs:
    """The library's own network in the same shape: equal chances of 0.5, and pairs that repeat what they did."""

    persistence: float = PERSISTENCE

    def draw(self, generator: Generator) -> Array:
        """Return who met, [day, focal, member]."""
        size = FOCAL + 2 * MEMBERS
        group = np.repeat([0, 1], [FOCAL, 2 * MEMBERS])
        network = Network(("focal", "member"), group, np.ones((DAYS, size), bool), np.array([[0, 0.5], [0.5, 0]]), self.persistence)
        edges = network.draw(generator)
        met = np.zeros((DAYS, FOCAL, 2 * MEMBERS), bool)
        met[edges.day, edges.left, edges.right - FOCAL] = True
        return met


def pair_differences(generator: Generator) -> Array:
    """Give each pair a low or a high chance, whatever its two people do with others."""
    return generator.choice([LOW, HIGH], (FOCAL, 2 * MEMBERS))


def group_tastes(generator: Generator) -> Array:
    """Give half of the focal people a high chance with every member of one group, and the rest with the other."""
    first = generator.permutation(FOCAL) < FOCAL / 2
    member_of_first = np.arange(2 * MEMBERS) < MEMBERS
    return np.where(first[:, None] == member_of_first, HIGH, LOW)


def reasons() -> dict[str, tuple[Reason, Chances]]:
    """Return each reason with its exact chances."""
    mixed = {h: (history_chances(LOW, h) + history_chances(HIGH, h)) / 2 for h in (0.0, PERSISTENCE)}
    square = (LOW**2 + HIGH**2) / 2
    return {
        "pairs repeat": (PersistentPairs(), summarize_histories(history_chances(0.5, PERSISTENCE), 0.25)),
        "pairs differ": (UnequalPairs(pair_differences), summarize_histories(mixed[0.0], 0.25)),
        "people prefer a group": (UnequalPairs(group_tastes), summarize_histories(mixed[0.0], square)),
        "both of the last kind and repeating": (UnequalPairs(group_tastes, PERSISTENCE), summarize_histories(mixed[PERSISTENCE], square)),
    }


def count_histories(met: Array) -> Array:
    """Count events and what they are out of, [4, 2], in the order of ``Chances``."""
    first, second, third = met
    today = met.reshape(DAYS, FOCAL, 2, MEMBERS).sum(3)
    pairs = [
        (met, np.ones_like(met)),
        (second & third, second),
        (first & second & third, first & second),
        (today * (today - 1), np.full(today.shape, MEMBERS * (MEMBERS - 1))),
    ]
    return np.array([[events.sum(), out_of.sum()] for events, out_of in pairs], float)


class Found(NamedTuple):
    """Pooled chances from many draws, their simulation errors, and what they are out of."""

    chances: Chances
    mcse: Chances
    out_of: Array


def simulate(reason: Reason, repetitions: int, scope: str, seed: int = SEED) -> Found:
    """Pool counts over independent draws. The error treats each draw, and not each pair, as one observation."""
    counts = np.stack([count_histories(reason.draw(stream(seed, number, "contacts", scope))) for number in range(repetitions)])
    events, out_of = counts.sum(0).T
    chances = np.divide(events, out_of, out=np.full(len(events), np.nan), where=out_of > 0)
    error = (counts[..., 0] - chances * counts[..., 1]).std(0, ddof=1) * repetitions**0.5
    return Found(Chances(*chances), Chances(*np.divide(error, out_of, out=np.full(len(events), np.nan), where=out_of > 0)), out_of)


def same_choice(habit: float, zones: int, seed: int = SEED) -> tuple[float, int]:
    """Return how often one person's first two events are with the same group, and among how many people.

    Each person of ``AgentEngine`` has a zone of their own, and two groups to choose from at equal rates.
    """
    world = World.create(["one"], np.full(zones, 4.0), [1], [0.5, 0.5], target_groups=["X", "Y"])
    events = AgentEngine(agents_per_group=1, habit=habit).draw(world, Pipeline(), stream(seed, 0, "contacts", f"habit {habit}")).events
    if events is None:
        raise ValueError("this engine does not track people")
    person, target = events["person"], events["target"]
    first = np.unique(person, return_index=True)[1]
    first = first[np.bincount(person)[person[first]] > 1]
    return float((target[first] == target[first + 1]).mean()), first.size


def show(expected: Mapping[str, tuple[Reason, Chances]], repetitions: int) -> str:
    """Format each reason's chances as text, as simulated and as calculated."""
    lines = [f"{'':36s}" + "".join(f"{name:30s}" for name in ("contact", "after a contact", "after two", "both of two in a group"))]
    for name, (reason, exact) in expected.items():
        found = simulate(reason, repetitions, name)
        cells = (f"{share:.1%} ±{1.96 * error:.1%} (exactly {true:.2%})" for share, error, true in zip(found.chances, found.mcse, exact, strict=True))
        lines.append(f"{name:36s}" + "".join(f"{cell:30s}" for cell in cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Print which worlds look alike."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    args = parser.parse_args(argv)
    question = SameGroupShare()
    print("Two worlds with the same records.")
    for name, cell in same_records().items():
        shares = (question.value(table, cell.groups) for table in (cell.truth(), cell.recorded()))
        print(f"{name:20s} true same-group share {next(shares):.1%}, recorded {next(shares):.1%}")
    print("\nWhy the same pairs meet again.")
    print(show(reasons(), args.repetitions))
    print("\nOne person's first two events are with the same group.")
    for habit in (0.0, HABIT):
        share, people = same_choice(habit, 50 * args.repetitions)
        error = 1.96 * (share * (1 - share) / people) ** 0.5
        print(f"habit {habit}: {share:.1%} ±{error:.1%} of {people} people (exactly {(1 + habit**2) / 2:.0%})")


if __name__ == "__main__":
    main()
