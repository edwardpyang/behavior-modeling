"""An infection that moves through a population day by day, along contacts that can repeat."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
from scipy import stats
from scipy.optimize import root_scalar

from socialsim.arrays import Array, Generator
from socialsim.network import Network
from socialsim.timing import day_chances

NEVER = -1
LOST = 1e-9  # Largest part of a course that may be left out.
MAX_COURSE = 200  # Days.
MAX_KINDS = 2_000  # Kinds of people who differ in group or activity.
TABLE = 2_000_000  # Largest table of chances to keep between cases.
DOUBLINGS = 20  # Of a daily rate of 1%, in the search for how fast cases fall.
ROUNDS, SETTLED = 20_000, 1e-10  # For the make-up of cases during early growth.


class Kinds(NamedTuple):
    """The ways in which an infection can go: chance [C], day of symptoms [C], and chance that a contact infects, [C, A].

    Days count from infection. The first column is the day after it.
    """

    weight: Array
    symptoms: Array
    risk: Array


@dataclass(frozen=True)
class Course:
    """The course of an infection in one person.

    Symptoms follow infection after a gamma ``incubation`` period with this mean and shape. A contact ``x`` days after the
    day of symptoms infects with chance ``risk * exp(-((x - peak) / sd)**2 / 2)``, so ``risk`` is the chance on the most
    infectious day. ``peak`` is often negative. Nobody infects on the day of their own infection.

    With chance ``isolated``, a person meets nobody from ``isolation_delay`` days after the day of symptoms.
    """

    incubation_mean: float
    incubation_shape: float
    peak: float
    sd: float
    risk: float
    isolated: float = 0.0
    isolation_delay: int = 0

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        if not all(0 < value < np.inf for value in (self.incubation_mean, self.incubation_shape, self.sd)) or not np.isfinite(self.peak):
            raise ValueError("incubation_mean, incubation_shape and sd must be positive, and peak finite")
        if not (0 <= self.risk <= 1 and 0 <= self.isolated <= 1):
            raise ValueError("risk and isolated must lie in [0, 1]")
        if self.isolation_delay != int(self.isolation_delay):
            raise ValueError("isolation_delay must be a whole number of days")

    def incubation(self) -> Array:
        """Return the chance that symptoms start 0, 1, 2, ... days after the day of infection."""
        scale = self.incubation_mean / self.incubation_shape
        longest = int(np.ceil(stats.gamma.isf(LOST, self.incubation_shape, scale=scale))) + 1
        if longest > MAX_COURSE:
            raise ValueError(f"incubation periods over {MAX_COURSE} days are too likely")

        def passed(time: Array) -> Array:
            chance: Array = stats.gamma.cdf(time, self.incubation_shape, scale=scale)
            return chance

        # Infection is equally likely at any time of its day.
        chance = day_chances(lambda time: time, passed, np.zeros(1), longest)[0]
        total: Array = chance / chance.sum()
        return total

    def kinds(self) -> Kinds:
        """Return every way in which the infection can go."""
        weight = self.incubation()
        symptoms = np.arange(len(weight))
        last = len(weight) + int(np.ceil(self.peak + stats.norm.isf(LOST) * self.sd))
        if last > MAX_COURSE:
            raise ValueError(f"people would infect others for more than {MAX_COURSE} days")
        day = np.arange(1, max(last, 1) + 1) - symptoms[:, None]
        risk = self.risk * np.exp(-(((day - self.peak) / self.sd) ** 2) / 2)
        if not self.isolated:
            return Kinds(weight, symptoms, risk)
        alone = np.where(day >= self.isolation_delay, 0, risk)
        return Kinds(np.r_[(1 - self.isolated) * weight, self.isolated * weight], np.r_[symptoms, symptoms], np.r_[risk, alone])


def first_infection(chance: Array, persistence: float, risk: Array) -> Array:
    """Return the chance that a person first infects another on each day, [C, P, A], if nobody else does.

    ``chance``, [P], is that of a fresh contact between the two, and ``persistence`` repeats what they did the day
    before, as in ``Network``. ``risk``, [C, A], is the chance that a contact infects, by course and day.
    """
    fresh = (1 - persistence) * chance
    met = np.broadcast_to(chance, (len(risk), len(chance)))
    apart = 1 - met
    found = np.empty((*met.shape, risk.shape[1]))
    for day in range(risk.shape[1]):
        if day:
            met, apart = persistence * met + fresh * (met + apart), persistence * apart + (1 - persistence - fresh) * (met + apart)
        found[..., day] = met * risk[:, [day]]
        # Once infected, a person cannot be infected again.
        met = met - found[..., day]
    return found


def growth_rate(cases: Callable[[float], float], total: float, precision: float) -> float:
    """Return the daily rate at which ``cases(rate)``, the discounted infections per case, is 1. ``total`` is ``cases(0)``."""
    # Nobody infects on the day of their own infection, so the rate lies between 0 and the logarithm of the total.
    edge = float(np.log(total))
    end = max(edge, 0.0) + 1e-6
    if edge < 0:
        # Go down in steps, because discounting by the full edge could overflow.
        end = -0.01
        now = cases(end)
        for _ in range(DOUBLINGS):
            if now >= 1:
                break
            end *= 2
            now = cases(end)
        if not 1 <= now < np.inf:
            raise ValueError(f"infections per case of {total:.1e} are too few to work out how fast cases fall")
    return float(root_scalar(lambda rate: cases(rate) - 1, bracket=sorted((-1e-6 if edge >= 0 else 0.0, end)), xtol=precision).root)


def _has_loop(others: Array) -> bool:
    """Say whether an infection can go on forever without returning to its source, given how many people each kind can meet, [K, K]."""
    # Set aside everyone who can meet at most one of the rest, again and again. Only a network without loops empties.
    left = np.ones(len(others), bool)
    while left.any():
        ends = left & (others[:, left].sum(1) <= 1)
        if not ends.any():
            return True
        left &= ~ends
    return False


class EpidemicDraw(NamedTuple):
    """One simulated epidemic, with one entry per person, [N] each. ``NEVER`` marks people who were not infected.

    ``infected`` and ``symptoms`` are days, and ``infector`` is a person, or ``NEVER`` for the first cases.
    """

    infected: Array
    symptoms: Array
    infector: Array


@dataclass(frozen=True)
class Epidemic:
    """An infection that starts with ``first_cases`` people, chosen at random, on day 0.

    People meet as in ``network``, whose days limit the epidemic. Everyone must be present on all of them. Each person can
    be infected once and is infected by the first contact that does so. Nothing changes over time, and nobody reacts.

    Pairs in a ``Network`` do not affect each other. So when a person is infected, the day on which they would first
    infect each other person can be drawn at once, and no contact without an infected person has to be drawn. This
    would be wrong for a network with limits on contacts or with shared events.
    """

    network: Network
    course: Course
    first_cases: int = 1

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        if not self.network.present.all():
            raise ValueError("everyone in the network must be present on every day")
        if not 1 <= self.first_cases <= self.network.group.size:
            raise ValueError("first_cases must be from 1 to the number of people")

    @cached_property
    def _courses(self) -> Kinds:
        return self.course.kinds()

    @cached_property
    def _people(self) -> tuple[Array, Array, Array]:
        """Return one person of each kind, each person's kind, [N], and the number of people of each kind."""
        network = self.network
        activity = np.ones(network.group.size) if network.activity is None else network.activity
        _, one, kind, count = np.unique(np.c_[network.group, activity], axis=0, return_index=True, return_inverse=True, return_counts=True)
        return one, kind.ravel(), count

    @cached_property
    def _members(self) -> list[Array]:
        """Return the people of each kind."""
        _, kind, count = self._people
        return np.split(np.argsort(kind, kind="stable"), count.cumsum()[:-1])

    @cached_property
    def _table(self) -> Array | None:
        """Chance of a first infection by a day, [infector's kind, course, other's kind, day], unless there are too many."""
        one, _, count = self._people
        if count.size**2 * self._courses.risk.size > TABLE:
            return None
        left, right = np.indices((count.size, count.size))
        chance = self.network.chance(one[left], one[right])
        return np.stack([first_infection(row, self.network.persistence, self._courses.risk).cumsum(2) for row in chance])

    def _infections(self, person: int, course: int, generator: Generator) -> tuple[Array, Array]:
        """Draw whom a case would infect if nobody else did, and after how many days."""
        _, kind, count = self._people
        if self._table is None:
            one = self._people[0]
            chance = self.network.chance(np.full(one.size, person), one)
            # Many kinds can share a chance, as when most people never meet.
            values, place = np.unique(chance, return_inverse=True)
            reach = first_infection(values, self.network.persistence, self._courses.risk[[course]])[0].cumsum(1)
            place, luck = place[kind], generator.random(kind.size)
            others = np.flatnonzero(luck < reach[place, -1])
            return others, 1 + (luck[others, None] >= reach[place[others]]).sum(1)
        # With few kinds, draw how many of each kind and then who, which costs little however many people there are.
        reach = self._table[kind[person], course]
        found = [np.zeros((2, 0), int)]
        for place, number in enumerate(generator.binomial(count, np.clip(reach[:, -1], 0, 1))):
            if number:
                who = self._members[place][generator.choice(count[place], number, replace=False, shuffle=False)]
                luck = generator.random(number) * reach[place, -1]
                found.append(np.array([who, 1 + (luck[:, None] >= reach[place]).sum(1)]))
        others, wait = np.concatenate(found, 1)
        return others, wait

    def draw(self, generator: Generator) -> EpidemicDraw:
        """Draw one epidemic."""
        days, size = self.network.present.shape
        due, infector = np.full(size, np.inf), np.full(size, NEVER)
        symptoms = np.full(size, NEVER)
        due[generator.choice(size, self.first_cases, replace=False)] = 0
        ways = self._courses.weight.cumsum()
        for day in range(days):
            for person in np.flatnonzero(np.floor(due) == day):
                course = min(int(np.searchsorted(ways, generator.random() * ways[-1], side="right")), len(ways) - 1)
                symptoms[person] = day + self._courses.symptoms[course]
                others, wait = self._infections(int(person), course, generator)
                # A time of day decides who came first if several people would infect one person on the same day.
                time = day + wait + generator.random(others.size)
                # The case is among the others here, and was infected earlier than any of this.
                sooner = time < due[others]
                due[others[sooner]], infector[others[sooner]] = time[sooner], person
        never = due >= days
        infector[never] = NEVER
        return EpidemicDraw(np.where(never, NEVER, np.where(never, 0, due)).astype(int), symptoms, infector)

    def early(self) -> Array:
        """Return how many people a typical case infects before and after the day of symptoms starts, by day, [2, A].

        Days count from the case's own infection, starting on the day after it. A typical case is one infected during
        early growth, when almost everyone can still be infected. That is not a person chosen at random. Active people are
        infected more often, and a typical case cannot infect the person who infected it, which matters if they meet every
        day. The very first cases have no such person and can infect a little more.

        This is exact if the people whom a case meets have not met other cases. That holds if every group is large and
        circles of contacts do not overlap. A small group that meets nobody else, but meets often, can set the answer
        although it would soon run out of people.

        It is 0 if contacts form no loop, as with separate couples or a chain of people. Every line of infections then
        ends, however great the risk, and there is no growth.
        """
        return self._early

    @cached_property
    def _early(self) -> Array:
        one, _, count = self._people
        if count.size > MAX_KINDS:
            raise ValueError(f"early growth is limited to {MAX_KINDS} kinds of people: got {count.size}")
        left, right = np.indices((count.size, count.size))
        chance = self.network.chance(one[left], one[right])
        weight, symptoms, risk = self._courses
        days = np.arange(1, risk.shape[1] + 1)
        # The chance on each day is a polynomial in the chance of a contact, of no higher degree than the day.
        degree = len(days)
        node = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
        found = first_infection((node + 1) / 2, self.network.persistence, risk)
        before = days < symptoms[:, None]
        by_day = np.stack([np.einsum("c,ca,cpa->ap", weight, part, found) for part in (before, ~before)])
        terms = np.linalg.solve(np.polynomial.chebyshev.chebvander(node, degree), by_day.reshape(-1, degree + 1).T).T
        # People of each kind whom a person could meet, without that person.
        others = count - np.eye(count.size)

        if not _has_loop(np.where(chance > 0, others, 0)) or not risk.any():
            return np.zeros((2, degree))

        def exposed(cases: Array) -> Array:
            """Return pairs of a case and someone it could infect, by kind, from cases by kind of infector and own kind."""
            pairs: Array = cases.sum(0)[:, None] * others - cases.T
            return pairs

        def grow(growth: float, cases: Array) -> tuple[float, Array]:
            """Return the factor by which discounted cases multiply, and their make-up, by repeated multiplication."""
            discount = np.tile(np.exp(-growth * days), 2)
            rate = np.clip(np.polynomial.chebyshev.chebval(2 * chance - 1, discount @ terms), 0, None)
            factor = 0.0
            for _ in range(ROUNDS):
                new = rate * exposed(cases)
                last, factor = factor, float(new.sum())
                if not factor > 0:
                    return 0.0, cases
                # Keeping half of the old make-up stops cases from swinging between two kinds.
                mixed = (new / factor + cases) / 2
                moved, cases = float(np.abs(mixed - cases).sum()), mixed / mixed.sum()
                if moved < SETTLED and abs(factor - last) < SETTLED * factor:
                    return factor, cases
            raise ValueError("early growth did not settle; groups that hardly meet may spread the infection equally fast, so ask about each alone")

        start = np.where(chance > 0, others * count[:, None], 0)
        total, cases = grow(0, start / start.sum())
        if not total > 0:
            return np.zeros((2, degree))
        growth = growth_rate(lambda rate: grow(rate, cases)[0], total, 1e-10)
        pairs = exposed(grow(growth, cases)[1])
        # Add up each polynomial over all pairs, one Chebyshev term at a time.
        place = 2 * chance - 1
        past, now, sums = np.ones_like(place), place, []
        for _ in range(degree + 1):
            sums.append((past * pairs).sum())
            past, now = now, 2 * place * now - past
        typical: Array = np.clip(terms @ np.array(sums), 0, None).reshape(2, degree)
        return typical


def days_to_reach(draw: EpidemicDraw, share: float) -> float:
    """Return the day by which this share of people had been infected, or NaN if it never happened."""
    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    days = np.sort(draw.infected[draw.infected != NEVER])
    needed = int(np.ceil(share * draw.infected.size - 1e-9))
    return float(days[needed - 1]) if len(days) >= needed else np.nan
