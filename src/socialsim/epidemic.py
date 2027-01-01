"""An infection that moves through a population day by day, along contacts that can repeat."""

from collections.abc import Callable, Iterator
from dataclasses import KW_ONLY, dataclass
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
CLASSES = 400  # People are sorted into about this many classes, or one for each group if there are more groups.
RANGE = 1e-4  # Classes tell activities apart down to this part of the highest.
TABLE = 2_000_000  # Largest table of hazards, unless there are fewer than STEPS chances in it.
STEPS, LOWEST = 50, 1e-12  # Chances to round up to, if there are too many for the table, and the lowest of them.
LISTED = 1.0  # Hazard of a pair above which listing every pair costs less than proposing some.
BLOCK = 2**16  # Pairs worked on at once.
BATCH = 2**20  # Infections to collect before they are compared, unless one case alone causes more.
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
    return _first_infection(chance, persistence, risk[:, None])


class Meeting(NamedTuple):
    """How contacts differ from usual after an infection. ``first``: on the first day after it, in all. ``fresh``, [A]: new ones, by day."""

    first: float
    fresh: Array


def _first_infection(chance: Array, persistence: float, risk: Array, meeting: Meeting | None = None) -> Array:
    """Do the same for any ``risk``, [..., A], whose first axes go together with those of ``chance``, and contacts that change."""
    fresh = (1 - persistence) * chance
    met = chance if meeting is None else np.minimum(chance * meeting.first, 1)
    met = np.broadcast_to(met, np.broadcast_shapes(chance.shape, risk.shape[:-1]))
    apart = 1 - met
    found = np.empty((*met.shape, risk.shape[-1]))
    for day in range(risk.shape[-1]):
        if day:
            if meeting is not None:
                fresh = (1 - persistence) * np.minimum(chance * meeting.fresh[day], 1)
            met, apart = persistence * met + fresh * (met + apart), persistence * apart + (1 - persistence - fresh) * (met + apart)
        found[..., day] = met * risk[..., day]
        # Once infected, a person cannot be infected again.
        met = met - found[..., day]
    return found


def hazard(chance: Array, persistence: float, risk: Array, meeting: Meeting | None = None) -> Array:
    """Return the hazard of a first infection up to each day, [..., A]: minus the logarithm of the chance that none came.

    It is infinite once an infection is certain. Axes are those of ``_first_infection``.
    """
    with np.errstate(divide="ignore"):
        total: Array = -np.log1p(-np.minimum(_first_infection(chance, persistence, risk, meeting).cumsum(-1), 1))
    return total


def highest_hazard(chance: Array, persistence: float, risk: Array, meeting: Meeting | None = None) -> Array:
    """Return a hazard up to each day, [..., A], that holds for this risk and for every lower one.

    A lower risk does not give a lower hazard on every day. A pair without an infection so far is then more likely to have
    met, and so to meet again. But the two never meet with a higher chance than a pair of which nothing is known.
    """
    met = chance if meeting is None else np.minimum(chance * meeting.first, 1)
    total = np.empty((*np.broadcast_shapes(chance.shape, risk.shape[:-1]), risk.shape[-1]))
    for day in range(risk.shape[-1]):
        if day and meeting is not None:
            met = persistence * met + (1 - persistence) * np.minimum(chance * meeting.fresh[day], 1)
        with np.errstate(divide="ignore"):
            total[..., day] = -np.log1p(-met * risk[..., day])
    return total.cumsum(-1)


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


class Classes(NamedTuple):
    """People sorted into classes of one group and similar activity.

    ``own``: each person's class, [N]. ``people``: everyone, by class, [N]. ``start``, ``count``: where each class starts
    there, and its size, [K]. ``top``: its most active person, [K]. ``equal``: whether everyone in a class is alike.
    """

    own: Array
    people: Array
    start: Array
    count: Array
    top: Array
    equal: bool


class Hazards(NamedTuple):
    """Hazards of a first infection that no pair exceeds.

    ``by_day``: hazard up to each day, [V, C, A], by chance of a contact and course. ``highest``: over all courses and
    days, [V]. ``place``: the chance that belongs to a pair of classes, [K, K]. ``load``: the most infections to expect
    from a case if nobody else causes any, [K]. ``exact``: whether pairs have exactly these hazards.
    """

    by_day: Array
    highest: Array
    place: Array
    load: Array
    exact: bool


def _blocks(sizes: Array) -> Iterator[tuple[Array, Array]]:
    """Go through entries of these sizes in blocks. Yield the entry to which each item belongs, and its place in there."""
    ends = sizes.cumsum()
    for low in range(0, ends[-1] if ends.size else 0, BLOCK):
        item = np.arange(low, min(low + BLOCK, ends[-1]))
        entry = np.searchsorted(ends, item, side="right")
        yield entry, item - (ends - sizes)[entry]


@dataclass(frozen=True)
class Epidemic:
    """An infection that starts with ``first_cases`` people on day 0: so many at random, or these people, by number.

    People meet as in ``network``, whose days limit the epidemic. Everyone must be present on all of them. Each person can
    be infected once and is infected by the first contact that does so. Nothing changes over time, and nobody reacts.

    Pairs in a ``Network`` do not affect each other. So when a person is infected, the day on which they would first
    infect each other person can be drawn at once, and no contact without an infected person has to be drawn. This
    would be wrong for a network with limits on contacts or with shared events.

    Everyone infected on one day is handled together. So time grows with the number of people and not of pairs, unless
    infected people would infect most of the others.

    Contacts, people and the outside can differ:

    - ``contacts``, [D], multiplies the chance of a fresh contact on each day, for everyone. With ``persistence``, pairs who
      met yesterday still meet again as often as before, so contacts follow with a delay.
    - ``protection``, [N], from 0 to 1, lowers the chance that a contact infects a person, each time. To make some people
      immune and others not, give them 1 and 0. It does not change whom a person infects.
    - ``arrivals``, [D]: how many people catch it elsewhere on each day. They are chosen from everyone, so some may have had it
      already, or be protected.
    """

    network: Network
    course: Course
    first_cases: int | Array = 1
    _: KW_ONLY
    contacts: Array | None = None
    protection: Array | None = None
    arrivals: Array | None = None

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        days, size = self.network.present.shape
        if not self.network.present.all():
            raise ValueError("everyone in the network must be present on every day")
        for name, length in (("contacts", days), ("protection", size), ("arrivals", days)):
            values = getattr(self, name)
            if values is not None:
                values = np.array(values, float)
                if values.shape != (length,) or not np.all((values >= 0) & np.isfinite(values)):
                    raise ValueError(f"{name} needs {length} numbers of at least 0: got shape {values.shape}")
                object.__setattr__(self, name, values)
        if self.protection is not None and self.protection.max() > 1:
            raise ValueError("protection must lie in [0, 1]")
        if self.arrivals is not None and (np.any(self.arrivals % 1) or self.arrivals.max() > size):
            raise ValueError("arrivals must be whole numbers, and at most the number of people")
        if self.contacts is not None and self.contacts.max() * self._likeliest() > 1:
            raise ValueError("contacts would raise the chance that two people meet above 1")
        if isinstance(self.first_cases, int | np.integer):
            if not 1 <= self.first_cases <= np.count_nonzero(self._open):
                raise ValueError("first_cases must be from 1 to the number of people who can be infected")
            return
        people = np.array(self.first_cases)
        if people.ndim != 1 or not people.size or people.dtype.kind not in "iu" or np.any((people < 0) | (people >= size)):
            raise ValueError("first_cases needs the numbers of people, from 0 to one less than there are")
        if len(np.unique(people)) != people.size:
            raise ValueError("first_cases names someone twice")
        object.__setattr__(self, "first_cases", people)

    @property
    def starting(self) -> int:
        """How many people are infected at the start."""
        return self.first_cases if isinstance(self.first_cases, int | np.integer) else len(self.first_cases)

    @cached_property
    def _open(self) -> Array:
        """Return the chance that a contact that infects others would infect each person, [N]."""
        return np.broadcast_to(1.0, self.network.group.size) if self.protection is None else 1 - self.protection

    def _likeliest(self) -> float:
        """Return the highest chance that any two people meet on a usual day."""
        size, group = self.network.group.size, self.network.group
        order = np.arange(size) if self.network.activity is None else np.argsort(-self.network.activity, kind="stable")
        # Only the two most active people of each group can be among them.
        first = np.unique(group[order], return_index=True)[1]
        rest = np.delete(order, first)
        people = np.r_[order[first], rest[np.unique(group[rest], return_index=True)[1]]]
        left, right = np.triu_indices(len(people), 1)
        return float(self.network.chance(people[left], people[right]).max()) if left.size else 0.0

    def _meeting(self, day: int) -> Meeting | None:
        """Return how contacts differ from usual for someone infected on a day. After the last day nothing is asked."""
        if self.contacts is None:
            return None
        later = np.minimum(np.arange(day + 1, day + 1 + self._courses.risk.shape[1]), len(self.contacts) - 1)
        return Meeting(float(self._average_contacts[later[0]]), self.contacts[later])

    @cached_property
    def _average_contacts(self) -> Array:
        """Return contacts on each day against a usual day, [D], when those of the day before are repeated."""
        found = np.array(self.contacts, float)
        for day in range(1, found.size):
            found[day] = self.network.persistence * found[day - 1] + (1 - self.network.persistence) * found[day]
        return found

    @cached_property
    def _courses(self) -> Kinds:
        return self.course.kinds()

    @cached_property
    def _people(self) -> tuple[Array, Array, Array]:
        """Return one person of each kind, each person's kind, [N], and the number of people of each kind."""
        order, first = self.network._kinds()
        count = np.diff(first, append=order.size)
        kind = np.empty_like(order)
        kind[order] = np.repeat(np.arange(count.size), count)
        return order[first], kind, count

    @cached_property
    def _classes(self) -> Classes:
        """Sort people into classes, each a run of kinds, because kinds are in order of group and activity."""
        one, kind, count = self._people
        network, first, equal = self.network, np.arange(count.size), True
        if count.size > CLASSES and network.activity is not None:
            activity = network.activity[one]
            steps = np.geomspace(RANGE, 1, max(1, CLASSES // len(network.groups)))[:-1] * activity.max()
            step = np.searchsorted(steps, activity)
            new = (np.diff(network.group[one]) != 0) | (np.diff(step) != 0)
            first, equal = np.flatnonzero(np.r_[True, new]), bool(new.all())
            kind = np.r_[0, new.cumsum()][kind]
        top, count = one[np.r_[first[1:], count.size] - 1], np.add.reduceat(count, first)
        # Sorting is much faster with small numbers.
        people = np.argsort(kind.astype(np.min_scalar_type(count.size)), kind="stable")
        return Classes(kind, people, count.cumsum() - count, count, top, equal)

    @cached_property
    def _chances(self) -> tuple[Array, Array, bool]:
        """Return chances of a contact that no pair exceeds, [V], which belongs to two classes, [K, K], and if it is their own."""
        top = self._classes.top
        most = max(TABLE // self._courses.risk.size // len(set(self._tables)), STEPS)
        step = max(1, BLOCK // top.size)
        chances = [self.network.chance(top[low : low + step, None], top) for low in range(0, top.size, step)]
        values, exact = np.zeros(1), self._classes.equal
        for chance in chances:
            values = np.union1d(values, chance)
            if values.size > most:
                # Chances between two of these are rounded up.
                values, exact = np.r_[0, np.geomspace(LOWEST, 1, most - 1)], False
                break
        return values, np.concatenate([np.searchsorted(values, chance).astype(np.int32) for chance in chances]), exact

    @cached_property
    def _tables(self) -> list[int]:
        """Return, for each day, [D], the first day whose table of hazards it can share, because contacts change in the same way."""
        days = len(self.network.present)
        if self.contacts is None:
            return [0] * days
        seen: dict[bytes, int] = {}
        meetings = [self._meeting(day) for day in range(days)]
        return [seen.setdefault(np.r_[meeting].tobytes(), day) for day, meeting in enumerate(meetings) if meeting is not None]

    @cached_property
    def _made(self) -> dict[int, Hazards]:
        """Hold tables of hazards by the first day that they are for. Together they stay about as small as one table would be."""
        return {}

    def _hazards(self, day: int) -> Hazards:
        """Return hazards for the most active people of each pair of classes and someone infected on this day.

        Nobody else in the classes has a higher one.
        """
        table = self._tables[day]
        if table not in self._made:
            self._made[table] = self._table(table)
        return self._made[table]

    def _table(self, day: int) -> Hazards:
        values, place, exact = self._chances
        # People who differ in protection share the hazard of the least protected.
        alike, risk = bool(np.ptp(self._open) == 0), self._courses.risk * self._open.max()
        by_day = (hazard if alike else highest_hazard)(values[:, None], self.network.persistence, risk, self._meeting(day))
        highest = by_day[..., -1].max(1)
        step = max(1, BLOCK // len(place))
        load = np.concatenate([np.minimum(highest, 1)[row] @ self._classes.count for row in np.split(place, range(step, len(place), step))])
        return Hazards(by_day, highest, place, load, exact and alike)

    def _attempts(self, day: int, hazards: Hazards, cases: Array, course: Array, free: Array, generator: Generator) -> Iterator[Array]:
        """Draw whom the cases of a day would infect if nobody else did, and after how many days.

        Yield blocks of cases, others and days, [3, P], for people who are ``free``, [N], only. A pair can appear several
        times, and only its earliest day counts.

        Let attempts come to a pair at random and independently, with the hazard up to a day as their expected number by
        that day. The chance that none has come is then the chance that no infection has, so the first attempt falls on
        the right day. The attempts on many pairs together are one Poisson number, and each falls on one of them at random.
        """
        own, people, start, count, *_ = self._classes
        highest, place = hazards.highest, hazards.place
        order = np.argsort(own[cases], kind="stable")
        cases, course = cases[order], course[order]
        number = np.bincount(own[cases], minlength=count.size)
        before, present = number.cumsum() - number, np.flatnonzero(number)
        rows = max(1, BLOCK // count.size)
        for low in range(0, present.size, rows):
            kinds = present[low : low + rows]
            pairs, peak = number[kinds, None] * count, highest[place[kinds]]
            listed = peak > LISTED
            some, all_pairs = generator.poisson(np.where(listed, 0, peak * pairs)), np.where(listed, pairs, 0)
            for every, sizes in ((False, some), (True, all_pairs)):
                row, other = np.nonzero(sizes)
                for entry, position in _blocks(sizes[row, other]):
                    kind, kind_of_other = kinds[row[entry]], other[entry]
                    if every:
                        left, right = np.divmod(position, count[kind_of_other])
                    else:
                        left, right = generator.integers(number[kind]), generator.integers(count[kind_of_other])
                    left, right = before[kind] + left, people[start[kind_of_other] + right]
                    # Dropping the others early saves most of the work late in an epidemic.
                    kept = free[right]
                    left, right, value = left[kept], right[kept], place[kind[kept], kind_of_other[kept]]
                    draw = self._first if every else self._some
                    kept, wait = draw(day, hazards, cases[left], right, course[left], value, generator)
                    yield np.array([cases[left[kept]], right[kept], wait])

    def _first(self, day: int, hazards: Hazards, left: Array, right: Array, course: Array, value: Array, generator: Generator) -> tuple[Array, Array]:
        """Draw the first infection of each pair. Return the places of pairs that have one, and after how many days."""
        by_day, _, _, _, exact = hazards
        # It comes when the hazard passes an exponential random number. Few pairs get there, so look for the day of those only.
        height = generator.exponential(size=left.size)
        kept = np.flatnonzero(height < by_day[value, course, -1])
        up_to = by_day[value[kept], course[kept]] if exact else self._pair_hazard(day, left[kept], right[kept], course[kept])
        wait = (up_to <= height[kept, None]).sum(1)
        infects = wait < up_to.shape[1]
        return kept[infects], wait[infects] + 1

    def _some(self, day: int, hazards: Hazards, left: Array, right: Array, course: Array, value: Array, generator: Generator) -> tuple[Array, Array]:
        """Draw the days of attempts that came at the highest hazard. Return the places of those that stand, and the days."""
        by_day, highest, _, _, exact = hazards
        # A random height below the highest hazard belongs to the day on which the hazard passes it, if it ever does.
        height = generator.random(left.size) * highest[value]
        kept = np.flatnonzero(height < by_day[value, course, -1])
        up_to = by_day[value[kept], course[kept]]
        wait = (up_to <= height[kept, None]).sum(1)
        if exact:
            return kept, wait + 1
        # Keep an attempt with the ratio of the pair's own hazard on that day to the one it was drawn with.
        own = self._pair_hazard(day, left[kept], right[kept], course[kept])
        ours, drawn = (np.diff(total, prepend=0)[np.arange(wait.size), wait] for total in (own, up_to))
        stands = generator.random(wait.size) * drawn < ours
        return kept[stands], wait[stands] + 1

    def _pair_hazard(self, day: int, left: Array, right: Array, course: Array) -> Array:
        """Return the hazard up to each day for each pair of a case of this day and another person, [P, A]."""
        risk = self._courses.risk[course] * self._open[right, None]
        return hazard(self.network.chance(left, right), self.network.persistence, risk, self._meeting(day))

    def draw(self, generator: Generator) -> EpidemicDraw:
        """Draw one epidemic."""
        days, size = self.network.present.shape
        symptoms, infector = np.full(size, NEVER), np.full(size, NEVER)
        # The earliest day on which someone infects each person, as known so far, and the time of that day.
        due, time = np.full(size, days, np.min_scalar_type(days)), np.full(size, np.inf)
        if isinstance(self.first_cases, int | np.integer):
            due[generator.choice(size if self.protection is None else np.flatnonzero(self._open), self.first_cases, replace=False)] = 0
        else:
            due[self.first_cases] = 0
        ways = self._courses.weight.cumsum()
        own = self._classes.own
        for day in range(days):
            if self.arrivals is not None and self.arrivals[day]:
                there = generator.choice(size, int(self.arrivals[day]), replace=False)
                there = there[(due[there] > day) & (generator.random(there.size) < self._open[there])]
                due[there], infector[there] = day, NEVER
            cases = np.flatnonzero(due == day)
            if not cases.size:
                continue
            hazards = self._hazards(day)
            course = np.minimum(np.searchsorted(ways, generator.random(cases.size) * ways[-1], side="right"), len(ways) - 1)
            symptoms[cases] = day + self._courses.symptoms[course]
            # Few cases at once if each could infect many people, which limits memory.
            batch = (hazards.load[own[cases]].cumsum() / BATCH).astype(int)
            for part in np.split(np.arange(cases.size), np.flatnonzero(np.diff(batch)) + 1):
                found = [np.zeros((3, 0), int), *self._attempts(day, hazards, cases[part], course[part], due > day, generator)]
                left, right, wait = np.concatenate(found, 1)
                when, known = day + wait, due[right]
                soon = when <= np.minimum(known, days - 1)
                left, right, when, known = left[soon], right[soon], when[soon], known[soon]
                np.minimum.at(due, right, when.astype(due.dtype))
                time[right[when < known]] = np.inf
                # Several attempts by one case on a day count once, or a case that meets someone often would be named too
                # often. Then a random time decides who was first on that day.
                right, left = np.divmod(np.unique((right * size + left)[when == due[right]]), size)
                luck = generator.random(right.size)
                np.minimum.at(time, right, luck)
                first = luck == time[right]
                infector[right[first]] = left[first]
        infected = np.where(due == days, NEVER, due.astype(int))
        return EpidemicDraw(infected, symptoms, infector)

    def early(self, day: int = 0) -> Array:
        """Return how many people a typical case infects before and after the day of symptoms starts, by day, [2, A].

        If ``contacts`` change, this is for an outbreak in which they stay as they are on ``day``.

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
        factor = 1.0 if self.contacts is None else float(self.contacts[day])
        if factor not in self._known:
            self._known[factor] = self._early(factor)
        return self._known[factor]

    @cached_property
    def _known(self) -> dict[float, Array]:
        """Hold results of ``early`` by factor of contacts."""
        return {}

    def _early(self, factor: float) -> Array:
        one, kind, count = self._people
        if self.protection is not None:
            # People who differ in protection are of different kinds here.
            _, one, count = np.unique(np.c_[kind, self.protection], axis=0, return_index=True, return_counts=True)
        if count.size > MAX_KINDS:
            raise ValueError(f"early growth is limited to {MAX_KINDS} kinds of people: got {count.size}")
        left, right = np.indices((count.size, count.size))
        chance = self.network.chance(one[left], one[right]) * factor
        weight, symptoms, risk = self._courses
        levels, level = np.unique(self._open[one], return_inverse=True)
        days = np.arange(1, risk.shape[1] + 1)
        # The chance on each day is a polynomial in the chance of a contact, of no higher degree than the day.
        degree = len(days)
        node = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
        before = days < symptoms[:, None]
        basis = np.polynomial.chebyshev.chebvander(node, degree)
        terms = []  # By how open people are to an infection: one polynomial for each day before and after symptoms, [2 A, degree + 1].
        for susceptible in levels:
            found = first_infection((node + 1) / 2, self.network.persistence, risk * susceptible)
            by_day = np.stack([np.einsum("c,ca,cpa->ap", weight, part, found) for part in (before, ~before)])
            terms.append(np.linalg.solve(basis, by_day.reshape(-1, degree + 1).T).T)
        columns = [level == place if len(levels) > 1 else slice(None) for place in range(len(levels))]
        # People of each kind whom a person could meet, without that person.
        others = count - np.eye(count.size)

        spreads = (chance > 0) & (levels[level] > 0) & (levels[level, None] > 0)
        if not _has_loop(np.where(spreads, others, 0)) or not risk.any():
            return np.zeros((2, degree))

        def exposed(cases: Array) -> Array:
            """Return pairs of a case and someone it could infect, by kind, from cases by kind of infector and own kind."""
            pairs: Array = cases.sum(0)[:, None] * others - cases.T
            return pairs

        def grow(growth: float, cases: Array) -> tuple[float, Array]:
            """Return the factor by which discounted cases multiply, and their make-up, by repeated multiplication."""
            discount = np.tile(np.exp(-growth * days), 2)
            rate = np.empty_like(chance)
            for there, term in zip(columns, terms, strict=True):
                rate[:, there] = np.clip(np.polynomial.chebyshev.chebval(2 * chance[:, there] - 1, discount @ term), 0, None)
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

        start = np.where(spreads, others * count[:, None], 0)
        total, cases = grow(0, start / start.sum())
        if not total > 0:
            return np.zeros((2, degree))
        growth = growth_rate(lambda rate: grow(rate, cases)[0], total, 1e-10)
        pairs = exposed(grow(growth, cases)[1])
        # Add up each polynomial over all pairs, one Chebyshev term at a time.
        typical = np.zeros((2, degree))
        for there, term in zip(columns, terms, strict=True):
            place, exposures = 2 * chance[:, there] - 1, pairs[:, there]
            past, now, sums = np.ones_like(place), place, []
            for _ in range(degree + 1):
                sums.append((past * exposures).sum())
                past, now = now, 2 * place * now - past
            typical += np.clip(term @ np.array(sums), 0, None).reshape(2, degree)
        return typical


def days_to_reach(draw: EpidemicDraw, share: float) -> float:
    """Return the day by which this share of people had been infected, or NaN if it never happened."""
    if not 0 < share <= 1:
        raise ValueError("share must be above 0 and at most 1")
    days = np.sort(draw.infected[draw.infected != NEVER])
    needed = int(np.ceil(share * draw.infected.size - 1e-9))
    return float(days[needed - 1]) if len(days) >= needed else np.nan
