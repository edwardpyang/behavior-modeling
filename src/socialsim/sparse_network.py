"""Draw contacts in time that grows with the number of contacts, and not with the number of pairs."""

from dataclasses import dataclass, field

import numpy as np

from socialsim import rng
from socialsim.arrays import Array, Generator
from socialsim.network import BLOCK_PAIRS, DailyEdges, Network

KEY_BYTES = 16  # Taken from the caller's generator for every draw, whatever the network, so that what follows stays the same.
LARGEST = np.iinfo(np.int64).max
MOST_PROPOSALS = 1.0  # For each pair, on average. Two groups that need more have their pairs listed. It never changes the distribution.


@dataclass(frozen=True)
class SparseNetwork(Network):
    """A ``Network`` for many people who each meet few. It takes the same settings and has exactly the same distribution.

    - **Draws differ** from those of ``Network`` with the same random numbers.
    - It gains nothing if most pairs meet on most days. Memory then grows with the number of pairs.
    - Networks that differ in chances, persistence or activity share less luck than two ``Network`` do. So comparing them
      with ``common_random_numbers`` takes more repetitions. If only recording differs, every contact is still shared.
    """

    sampler: str = field(default="proposals 1", init=False)  # Only for the manifest.

    def __post_init__(self) -> None:
        """Refuse impossible values, and more people than contacts can be numbered for."""
        super().__post_init__()
        days, people = self.present.shape
        if days * people**2 > LARGEST:
            raise ValueError(f"{people} people on {days} days have too many pairs to number")

    def draw(self, generator: Generator, block: int = BLOCK_PAIRS) -> DailyEdges:
        """Draw every contact.

        ``block`` limits how many pairs are listed at once where pairs must be listed. It does not change the result.
        """
        days, people = self.present.shape
        found = _draw(self, int.from_bytes(generator.bytes(KEY_BYTES), "little"), block)
        left, right = np.divmod(np.concatenate(found), people)
        return DailyEdges(np.repeat(np.arange(days), [len(pairs) for pairs in found]), left, right, n_days=days, n_people=people)


def _draw(network: Network, key: int, block: int) -> list[Array]:
    """Return the pairs that meet on each day, as sorted numbers ``left * N + right``.

    A new contact starts a run, whose length is drawn at once. New contacts are drawn among everyone and before looking at
    who is there, so one person's absence changes only pairs with that person.
    """
    (days, people), again = network.present.shape, network.persistence
    fresh = _FreshContacts(network)
    met, end, found = np.zeros(0, int), np.zeros(0, int), []
    before = np.zeros(people, bool)
    for day, here in enumerate(network.present):
        new = fresh.draw(rng.stream(key, day, "contacts"), block)
        luck = rng.stream(key, day, "runs")
        left, right = np.divmod(new, people)
        # A pair that is there every day draws afresh with this chance. Otherwise it repeats what it did, met or not.
        redrawn = luck.random(new.size) < 1 - again
        stops = (1 - again) * (1 - network.chance(left, right))
        lasts = _lengths(stops, luck.standard_exponential(new.size), days)
        stayed = here & before
        both = stayed[left] & stayed[right]
        # A pair that met yesterday follows its run. On the day after the run it does not meet, even if it is among the new.
        starts = here[left] & here[right] & (~both | (redrawn & ~_among(new, met)))
        goes_on = (end > day) & stayed[met // people] & stayed[met % people]
        met, end = np.r_[met[goes_on], new[starts]], np.r_[end[goes_on], day + lasts[starts]]
        order = np.argsort(met, kind="stable")
        met, end = met[order], end[order]
        found.append(met)
        before = here
    return found


def _lengths(stops: Array, luck: Array, most: int) -> Array:
    """Return how many days each run lasts, at least 1 and at most ``most``, if it stops after each day with this chance."""
    with np.errstate(divide="ignore", invalid="ignore"):
        days = np.floor(luck / -np.log1p(-stops)) + 1
    lengths: Array = np.where(stops > 0, np.minimum(days, most), most).astype(int)
    return lengths


def _among(values: Array, known: Array) -> Array:
    """Say which values are in ``known``, which is sorted."""
    if not known.size:
        return np.zeros(values.size, bool)
    found: Array = known[np.minimum(np.searchsorted(known, values), known.size - 1)] == values
    return found


class _FreshContacts:
    """Draws which pairs would meet on a day if everyone were there and nobody had met before.

    Let x be the odds that a pair meets, which is the odds of their groups times both activities. If a Poisson number of
    proposals with mean log(1 + x) comes to the pair, the chance of at least one is x / (1 + x), as it should be. Proposals
    are drawn with mean x instead, because x is a product: their number depends on total activities, and each person is
    chosen in proportion to activity. Each is then kept with chance log(1 + x) / x, which is never above 1.

    Where that would take more proposals than there are pairs, every pair is listed.
    """

    def __init__(self, network: Network) -> None:
        group, count = network.group, len(network.groups)
        self.network, self.people = network, group.size
        self.activity = np.ones(self.people) if network.activity is None else network.activity
        self.order = np.argsort(group, kind="stable")
        size = np.bincount(group, minlength=count)
        self.first = np.r_[0, size.cumsum()]  # Where each group begins in ``order``.
        # The number of each person's group, plus the share of its activity that comes before them. Groups are added up on
        # their own, because a very active one would take the last digits of the next.
        self.total, self.start = np.zeros(count), np.repeat(np.arange(count, dtype=float), size)
        for place in range(count):
            members = slice(self.first[place], self.first[place + 1])
            with np.errstate(over="ignore"):
                running = self.activity[self.order[members]].cumsum()
            if running.size:
                self.total[place] = running[-1]
                if np.isfinite(running[-1]):  # Otherwise its pairs are listed, and nobody is picked from it.
                    self.start[members][1:] += running[:-1] / running[-1]
        self.one, self.other = np.triu_indices(count)
        same, chance = self.one == self.other, network.probability[self.one, self.other]
        pairs = np.where(same, size[self.one] * (size[self.one] - 1) // 2, size[self.one] * size[self.other])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.odds = chance / (1 - chance)
            mean = self.odds * self.total[self.one] * self.total[self.other] * np.where(same, 0.5, 1)
        mean[(chance == 0) | (pairs == 0)] = 0
        self.listed = np.flatnonzero(mean > MOST_PROPOSALS * pairs)
        mean[self.listed] = 0
        self.mean = mean

    def draw(self, generator: Generator, block: int) -> Array:
        """Return the pairs, as sorted numbers ``left * N + right``."""
        kind = np.repeat(np.arange(self.mean.size), generator.poisson(self.mean))
        one, other = self._pick(self.one[kind], generator), self._pick(self.other[kind], generator)
        odds = self.odds[kind] * self.activity[one] * self.activity[other]
        kept = (generator.random(kind.size) * odds < np.log1p(odds)) & (one != other)
        found = [self._number(one[kept], other[kept])]
        for place in self.listed:
            found += self._list(int(self.one[place]), int(self.other[place]), generator, block)
        return np.unique(np.concatenate(found))

    def _pick(self, group: Array, generator: Generator) -> Array:
        """Draw a person from each of these groups in proportion to activity."""
        place = np.searchsorted(self.start, group + generator.random(group.size), side="right") - 1
        # Rounding could lead just outside the group.
        person: Array = self.order[np.clip(place, self.first[group], self.first[group + 1] - 1)]
        return person

    def _list(self, one: int, other: int, generator: Generator, block: int) -> list[Array]:
        """Go through every pair of people of two groups. Within a group each pair comes twice, and the second is left out."""
        here, there = (self.order[self.first[group] : self.first[group + 1]] for group in (one, other))
        found = []
        for start in range(0, here.size * there.size, block):
            row, column = np.divmod(np.arange(start, min(start + block, here.size * there.size)), there.size)
            left, right = here[row], there[column]
            meets = generator.random(left.size) < self.network.chance(left, right)
            if one == other:
                meets &= left < right
            found.append(self._number(left[meets], right[meets]))
        return found

    def _number(self, one: Array, other: Array) -> Array:
        number: Array = np.minimum(one, other) * self.people + np.maximum(one, other)
        return number
