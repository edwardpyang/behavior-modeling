"""Draw contacts in time that grows with the number of contacts, and not with the number of pairs."""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.special import logit

from socialsim import rng
from socialsim.arrays import Array, Generator
from socialsim.network import BLOCK_PAIRS, DailyEdges, Network, blocks, check_block

KEY_BYTES = 16  # Taken from the caller's generator for every draw, whatever the network, so that what follows stays the same.
LARGEST = np.iinfo(np.int64).max
MOST_PROPOSALS = 1.0  # For a pair, on average. Pairs that need more are listed. It never changes the distribution.


@dataclass(frozen=True)
class SparseNetwork(Network):
    """A ``Network`` for many people who each meet few. It takes the same settings and has exactly the same distribution.

    - **Draws differ** from those of ``Network`` with the same random numbers.
    - It gains nothing if most pairs meet on most days. Memory then grows with the number of pairs.
    - Networks that differ in chances, persistence or activity share less luck than two ``Network`` do. So comparing them
      with ``common_random_numbers`` takes more repetitions. If only recording differs, every contact is still shared.
    """

    sampler: str = field(default="proposals 2", init=False)  # Only for the manifest.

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
        check_block(block)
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


class _Partners(NamedTuple):
    """The people of one group, as partners of everyone in the same and later groups. People go by place: in order of group and activity.

    ``first``: where the group starts.
    ``before``: logarithm of the total activity in the group, from its least active person up to each one.
    ``who``, ``odds``, ``end``, ``mean``: people for whom partners are proposed, the logarithm of their own part of the odds,
    the place where their partners with low odds end, and the mean number of proposals.
    ``active``, ``start``, ``count``: people whose partners are listed, the place of the first, and how many there are.
    """

    first: int
    before: Array
    who: Array
    odds: Array
    end: Array
    mean: Array
    active: Array
    start: Array
    count: Array


class _FreshContacts:
    """Draws which pairs would meet on a day if everyone were there and nobody had met before.

    Let x be the odds that a pair meets, which is the odds of their groups times both activities. If a Poisson number of
    proposals with mean log(1 + x) comes to the pair, the chance of at least one is x / (1 + x), as it should be. Proposals
    are drawn with mean x instead, because x is a product: a person gets a number that depends on the total activity of all
    partners, and each partner is chosen in proportion to activity. Each proposal is then kept with chance log(1 + x) / x.

    Pairs with x above ``MOST_PROPOSALS`` are listed and not proposed. They are easy to find, because they are a person's
    most active partners in each group. A pair with x up to 1 costs x proposals and meets with a chance of at least x / 2, and
    a listed pair meets with a chance of at least a half. So proposals and listed pairs together are at most twice the
    expected contacts, however unevenly activity is spread.

    What is kept for partners grows with people times groups: about 16 bytes for each person and group.
    """

    def __init__(self, network: Network) -> None:
        group, size = network.group, network.group.size
        effort = np.zeros(size) if network.activity is None else np.log(network.activity)
        self.network = network
        self.order = np.lexsort((effort, group))
        self.effort = effort[self.order]
        group = group[self.order]
        with np.errstate(divide="ignore"):
            most = np.log(MOST_PROPOSALS)
        odds = logit(network.probability)
        self.partners = []
        for there in np.unique(group):
            # Not ``there + 1``, which could pass the largest number of a small integer type.
            first, last = np.searchsorted(group, there), np.searchsorted(group, there, side="right")
            # Everyone here or in a later group. In the same group only less active people are partners, so each pair comes once.
            who = np.arange(first, size)
            end = np.minimum(who, last)
            own = odds[group[who], there] + self.effort[who]
            # With a chance of 0 and a limit of 0 this is NaN, which comes last. Nobody is then listed, as it should be.
            with np.errstate(invalid="ignore"):
                split = first + np.searchsorted(self.effort[first:last], most - own, side="right")
            split = np.minimum(split, end)
            # Logarithms, because products and totals of activities can leave the range of numbers.
            before = np.logaddexp.accumulate(self.effort[first:last])
            some = np.flatnonzero((split > first) & (own > -np.inf))
            mean = np.exp(own[some] + before[split[some] - first - 1])
            rest = np.flatnonzero(split < end)
            self.partners.append(_Partners(int(first), before, who[some], own[some], split[some], mean, who[rest], split[rest], (end - split)[rest]))

    def draw(self, generator: Generator, block: int) -> Array:
        """Return the pairs, as sorted numbers ``left * N + right``."""
        found = [np.zeros(0, int)]
        for partners in self.partners:
            found.append(self._propose(partners, generator))
            found += self._list(partners, generator, block)
        return np.unique(np.concatenate(found))

    def _propose(self, partners: _Partners, generator: Generator) -> Array:
        """Draw proposals to the pairs of one group with low odds, and keep some."""
        row = np.repeat(np.arange(partners.who.size), generator.poisson(partners.mean))
        # A share of the total activity of the possible partners, which is above 0, and then the person with whom it is reached.
        total = partners.before[partners.end[row] - partners.first - 1]
        other = partners.first + np.searchsorted(partners.before, total + np.log1p(-generator.random(row.size)))
        odds = np.exp(partners.odds[row] + self.effort[other])
        kept = generator.random(row.size) * odds < np.log1p(odds)
        return self._number(partners.who[row[kept]], other[kept])

    def _list(self, partners: _Partners, generator: Generator, block: int) -> list[Array]:
        """Go through every pair of one group with high odds."""
        found = []
        for row, place in blocks(partners.count, block):
            one, other = partners.active[row], partners.start[row] + place
            meets = generator.random(row.size) < self.network.chance(self.order[one], self.order[other])
            found.append(self._number(one[meets], other[meets]))
        return found

    def _number(self, one: Array, other: Array) -> Array:
        """Return the number of the pair of people in two places."""
        one, other = self.order[one], self.order[other]
        number: Array = np.minimum(one, other) * self.order.size + np.maximum(one, other)
        return number
