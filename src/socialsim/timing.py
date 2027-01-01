"""When infection happens, measured from the infector's first symptoms, and dates that record it badly."""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from socialsim.arrays import Array, Generator, Settings
from socialsim.world import Groups

PAIR_DAYS = "pairs by day"
TAIL = 1e-11  # Chance beyond either end of the days that are followed.
# Times of day at which infection can happen, and their weights. Fits use them often, so work them out once.
_NODE, _WEIGHT = np.polynomial.legendre.leggauss(16)
TIME_OF_DAY, TIME_WEIGHT = (_NODE + 1) / 2, _WEIGHT / 2
HEAP_REACH = 2  # Infections at most this many days from the day of symptoms can be written down as that day.
MAX_DAYS = 400

Curve = Callable[[Array], Array]


class Reversed(StrEnum):
    """What happens to a pair if the infected person fell ill first, by the recorded dates."""

    KEPT = "kept"
    DROPPED = "dropped"
    TURNED = "turned around"


class PairRecords(NamedTuple):
    """Distinct records of pairs, in days after the day on which the infector's symptoms began.

    Infection happened on some day from ``first`` to ``last``, and the infected person's symptoms began on day
    ``onset``. ``count`` pairs have these dates.
    """

    first: Array
    last: Array
    onset: Array
    count: Array

    @classmethod
    def create(cls, first: ArrayLike, last: ArrayLike, onset: ArrayLike) -> Self:
        """Collect one entry per pair, after checking that its dates are possible."""
        dates = [np.asarray(values) for values in (first, last, onset)]
        if dates[0].ndim != 1 or not dates[0].size or len({values.shape for values in dates}) != 1:
            raise ValueError("first, last and onset need one entry for each pair")
        if not all(np.all(values == np.floor(values)) for values in dates):
            raise ValueError("dates must be whole days")
        if np.any(dates[0] > dates[1]) or np.any(dates[1] > dates[2]):
            raise ValueError("each window must end no earlier than it starts, and no later than the infected person's symptoms")
        rows, count = np.unique(np.stack(dates, 1).astype(int), axis=0, return_counts=True)
        return cls(rows[:, 0], rows[:, 1], rows[:, 2], count)


def day_chances(before: Curve, incubation: Curve, days: Array, lags: int) -> Array:
    """Return the chance of infection on each day and of symptoms 0, 1, 2, ... ``lags - 1`` days later, [D, lags].

    ``before(t)`` is the chance of infection before time ``t``, where 0 is the moment that the infector's symptoms
    began. ``incubation(t)`` is the chance that symptoms follow within ``t`` days. The infector's symptoms are
    equally likely to begin at any time of day 0, so one day before that moment can still be day 0.
    """
    infected = before(days[:, None] + TIME_OF_DAY) - before(days[:, None] + TIME_OF_DAY - 1)
    passed = incubation(np.arange(lags + 1)[:, None] - TIME_OF_DAY)
    chance: Array = (infected * TIME_WEIGHT) @ np.diff(passed, axis=0).T
    return chance


@dataclass(frozen=True)
class Pairs:
    """Pairs of an infector and a person infected by them.

    Infection happens at a normally distributed time, with this ``mean`` and ``sd`` in days after the infector's
    first symptoms, so it is often negative. The infected person's symptoms follow after an independent incubation
    period, which has a gamma distribution with this mean and shape.

    ``together`` is how many pairs come from one event: the same infector infects that many people at the same
    time. It leaves the expected records alone and makes pairs depend on each other.
    """

    mean: float
    sd: float
    incubation_mean: float
    incubation_shape: float
    pairs: int
    together: int = 1

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        if not np.isfinite(self.mean) or not all(0 < value < np.inf for value in (self.sd, self.incubation_mean, self.incubation_shape)):
            raise ValueError("mean must be finite, and sd, incubation_mean and incubation_shape positive")
        if self.pairs < 1 or self.together < 1:
            raise ValueError("pairs and together must be at least 1")

    @property
    def share_before(self) -> float:
        """The share of infections that happen before the infector's symptoms."""
        return float(stats.norm.cdf(-self.mean / self.sd))

    def days(self) -> tuple[int, int]:
        """Return the first and last day on which anything in a pair can happen."""
        spread = stats.norm.isf(TAIL) * self.sd
        longest = stats.gamma.isf(TAIL, self.incubation_shape, scale=self.incubation_mean / self.incubation_shape)
        low, high = int(np.floor(self.mean - spread)), int(np.ceil(self.mean + spread + longest)) + 1
        if high - low > MAX_DAYS:
            raise ValueError(f"these times spread over more than {MAX_DAYS} days")
        return low, high

    def expected(self, days: Array) -> Array:
        """Return expected pairs infected before and after the infector's symptoms, by day infected and lag, [2, D, D]."""

        def incubation(time: Array) -> Array:
            chance: Array = stats.gamma.cdf(time, self.incubation_shape, scale=self.incubation_mean / self.incubation_shape)
            return chance

        def before(time: Array) -> Array:
            chance: Array = stats.norm.cdf(np.minimum(time, 0), self.mean, self.sd)
            return chance

        def after(time: Array) -> Array:
            chance: Array = stats.norm.cdf(np.maximum(time, 0), self.mean, self.sd)
            return chance

        expected: Array = self.pairs * np.stack([day_chances(curve, incubation, days, len(days)) for curve in (before, after)])
        return expected


@dataclass(frozen=True)
class Dates(Settings):
    """How dates go wrong. Everything is off by default. The steps happen in this order.

    ``followed``: daily growth rate of an outbreak that is analyzed while it grows. Most infectors then fell ill
    recently, and a pair is seen only once both people have symptoms, so pairs that take longer are missed.
    ``recall``: standard deviation, in days, of errors in the infector's day of symptoms. It is the zero of the clock,
    so it moves every other date. The infected person's own day is taken as right.
    ``traced_from``: contacts are traced from this day only, such as -2. Pairs infected earlier are missed, and windows
    start no earlier.
    ``heaped``: chance that an infection within two days of the day of symptoms is written down as that day.
    ``window``: chance that the day of infection is known only to lie among 1, 2, 3, ... days. It is equally likely to be
    any of them. Windows end when the infected person falls ill.
    ``reversed``: what happens to pairs in which the infected person fell ill first.
    """

    window: ArrayLike = (1.0,)
    followed: float = 0.0
    recall: float = 0.0
    traced_from: int | None = None
    heaped: float = 0.0
    reversed: Reversed = Reversed.KEPT

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        super().__post_init__()
        lengths = self.lengths()
        if lengths.ndim != 1 or not lengths.size or np.any(lengths < 0) or not np.isclose(lengths.sum(), 1):
            raise ValueError("window must be chances that add up to 1")
        if not 0 <= self.heaped <= 1 or not 0 <= self.followed < np.inf or not 0 <= self.recall < np.inf:
            raise ValueError("heaped must be between 0 and 1, and followed and recall finite and not negative")
        object.__setattr__(self, "reversed", Reversed(self.reversed))

    def lengths(self) -> Array:
        """Return the chance of windows with 1, 2, 3, ... days."""
        return np.asarray(self.window, float)

    @property
    def largest_error(self) -> int:
        """The largest error in remembering a day of symptoms."""
        return int(np.ceil(stats.norm.isf(TAIL) * self.recall))

    def expected(self, pairs: Array, days: Array) -> Array:
        """Turn pairs by day infected and lag, [D, D], into records by first day, further days and day of symptoms, [D, W, D]."""
        size, zero = len(days), -int(days[0])
        # From here on the second axis is the day of symptoms, on the same scale as the first.
        shown = np.zeros((size, size))
        place, lag = np.nonzero(np.add.outer(np.arange(size), np.arange(size)) < size)
        shown[place, place + lag] = pairs[place, lag]
        shown = shown * np.exp(-self.followed * np.maximum(days, 0))
        shown = self._remembered(shown)
        if self.traced_from is not None:
            shown = np.where(days[:, None] < self.traced_from, 0, shown)
        lengths = self.lengths()
        records = np.zeros((size, len(lengths), size))
        near = (np.abs(days)[:, None] <= HEAP_REACH) & (days >= 0)
        records[zero, 0] += self.heaped * np.where(near, shown, 0).sum(0)
        shown = np.where(near, 1 - self.heaped, 1) * shown
        start, onset = np.arange(size)[:, None], np.arange(size)
        floor = 0 if self.traced_from is None else np.clip(self.traced_from + zero, 0, size - 1)
        for more, chance in enumerate(lengths):
            for earlier in range(more + 1):
                first = np.maximum(start - earlier, floor)
                last = np.minimum(start - earlier + more, onset)
                used = shown > 0
                index = [np.broadcast_to(values, shown.shape)[used] for values in (first, last - first, onset)]
                np.add.at(records, tuple(index), chance / (more + 1) * shown[used])
        return self._ordered(records, zero)

    def _remembered(self, shown: Array) -> Array:
        """Move the infector's day of symptoms, and so every other date the opposite way."""
        if not self.recall:
            return shown
        error = np.arange(-self.largest_error, self.largest_error + 1)
        chance = np.diff(stats.norm.cdf(np.r_[error - 0.5, error[-1] + 0.5] / self.recall))
        moved = np.zeros_like(shown)
        size = len(shown)
        for shift, weight in zip(error, chance, strict=True):
            old, new = slice(max(shift, 0), size + min(shift, 0)), slice(max(-shift, 0), size - max(shift, 0))
            moved[new, new] += weight * shown[old, old]
        return moved

    def _ordered(self, records: Array, zero: int) -> Array:
        if self.reversed is Reversed.KEPT:
            return records
        result = records.copy()
        result[:, :, :zero] = 0
        if self.reversed is Reversed.TURNED:
            first, more, onset = np.nonzero(records[:, :, :zero])
            # The clock now starts with the other person's symptoms.
            np.add.at(result, (first - onset + zero, more, 2 * zero - onset), records[first, more, onset])
        return result

    def draw(self, infected: Array, onset: Array, event: Array, generator: Generator) -> Array:
        """Turn the true days of each pair into its first day, last day and day of symptoms, [pairs seen, 3].

        ``event`` numbers the event in which each pair's infection happened. Pairs from one event share its errors.
        """
        events = int(event[-1]) + 1
        seen = generator.random(len(infected)) < np.exp(-self.followed * np.maximum(onset, 0))
        moved = np.rint(generator.normal(0, self.recall, events)).astype(int)[event] if self.recall else 0
        infected, onset = infected - moved, onset - moved
        more = generator.choice(len(self.lengths()), events, p=self.lengths())[event]
        first = infected - np.floor(generator.random(events)[event] * (more + 1)).astype(int)
        last = np.minimum(first + more, onset)
        if self.traced_from is not None:
            seen &= infected >= self.traced_from
            first = np.maximum(first, self.traced_from)
        heaped = (generator.random(events)[event] < self.heaped) & (np.abs(infected) <= HEAP_REACH) & (onset >= 0)
        first, last = np.where(heaped, 0, first), np.where(heaped, 0, last)
        if self.reversed is Reversed.DROPPED:
            seen &= onset >= 0
        elif self.reversed is Reversed.TURNED:
            turned = onset < 0
            first, last, onset = np.where(turned, first - onset, first), np.where(turned, last - onset, last), np.abs(onset)
        rows: Array = np.stack([first, last, onset], 1)[seen]
        return rows


@dataclass(frozen=True)
class PairCell:
    """One condition for an experiment: pairs, and what their dates say.

    Records count pairs by first possible day of infection, number of further days, and day of the infected person's
    symptoms. The truth counts them by whether infection came before the infector's symptoms, day and lag.
    """

    pairs: Pairs
    dates: Dates = field(default_factory=Dates)

    @property
    def groups(self) -> Groups:
        """What the records count, and the days that they cover."""
        return Groups((PAIR_DAYS,), tuple(str(day) for day in self._days()))

    def truth(self) -> Array:
        """Return expected pairs infected before and after the infector's symptoms, by day infected and lag, [2, D, D]."""
        return self.pairs.expected(self._days())

    def recorded(self) -> Array:
        """Return expected records, [D, W, D]."""
        return self.dates.expected(self.truth().sum(0), self._days())

    def draw(self, generator: Generator) -> Array:
        """Return one random set of records, [D, W, D]."""
        world, size = self.pairs, self.pairs.pairs
        event = np.arange(size) // world.together
        events = int(event[-1]) + 1
        infected = generator.normal(world.mean, world.sd, events) + generator.random(events)
        onset = infected[event] + generator.gamma(world.incubation_shape, world.incubation_mean / world.incubation_shape, size)
        rows = self.dates.draw(np.floor(infected).astype(int)[event], np.floor(onset).astype(int), event, generator)
        days = self._days()
        counts = np.zeros((len(days), len(self.dates.lengths()), len(days)), int)
        place = np.clip(rows - days[0], 0, len(days) - 1)
        np.add.at(counts, (place[:, 0], place[:, 1] - place[:, 0], place[:, 2]), 1)
        return counts

    def _days(self) -> Array:
        low, high = self.pairs.days()
        low -= self.dates.largest_error + len(self.dates.lengths()) - 1
        high += self.dates.largest_error
        if self.dates.reversed is Reversed.TURNED:
            high = max(high, -low)
        days: Array = np.arange(min(low, -1), max(high, 1) + 1)
        return days
