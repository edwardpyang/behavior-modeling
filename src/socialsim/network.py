"""Who meets whom each day, among people who persist and can keep meeting the same person."""

from collections.abc import Iterator
from dataclasses import KW_ONLY, dataclass
from functools import cached_property
from typing import Any

import numpy as np
from scipy.special import expit, logit

from socialsim.arrays import Array, Generator

BLOCK_PAIRS = 2**18  # Pairs of people worked on at once. It limits memory and never changes who meets.


@dataclass(frozen=True)
class DailyEdges:
    """Pairs of people who met, one entry per pair and day, sorted by day, left and right.

    ``left`` is always the smaller number of the two, because a contact has no direction. ``n_days`` and ``n_people``
    keep the days without contacts and the people without any.
    """

    day: Array
    left: Array
    right: Array
    _: KW_ONLY
    n_days: int
    n_people: int

    def __post_init__(self) -> None:
        """Refuse impossible, repeated or unsorted entries."""
        if self.n_days < 1 or self.n_people < 1:
            raise ValueError("n_days and n_people must be at least 1")
        for name in ("day", "left", "right"):
            values = np.asarray(getattr(self, name))
            if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
                raise ValueError(f"{name} must be a list of whole numbers")
            object.__setattr__(self, name, values.astype(int))
        if not len(self.day) == len(self.left) == len(self.right):
            raise ValueError("day, left and right need one entry for each contact")
        if np.any((self.day < 0) | (self.day >= self.n_days)):
            raise ValueError("day must be from 0 to n_days - 1")
        if np.any((self.left < 0) | (self.left >= self.right) | (self.right >= self.n_people)):
            raise ValueError("each contact needs 0 <= left < right < n_people")
        if np.any(np.diff(edge_codes(self)) <= 0):
            raise ValueError("contacts must be sorted by day, left and right, without repeats")


def edge_codes(edges: DailyEdges) -> Array:
    """Return one number for each pair and day. The same pair one day later is ``n_people**2`` higher."""
    codes: Array = (edges.day * edges.n_people + edges.left) * edges.n_people + edges.right
    return codes


def check_seen(edges: DailyEdges, seen: Array) -> None:
    """Raise if ``seen``, [D, N], has another shape, or lacks anyone who has a contact that day."""
    if seen.shape != (edges.n_days, edges.n_people):
        raise ValueError(f"contacts cover {(edges.n_days, edges.n_people)} days and people, not {seen.shape}")
    if not np.all(seen[edges.day, edges.left] & seen[edges.day, edges.right]):
        raise ValueError("someone has a contact on a day when they are absent or not visible")


def _both_ways(counts: Array) -> Array:
    """Split each contact half and half between its two orientations. One within a group stays whole."""
    halves: Array = (counts + counts.swapaxes(-1, -2)) / 2
    return halves


def count_by_group(edges: DailyEdges, group: Array, n_groups: int) -> Array:
    """Count contacts by day and pair of groups, [D, G, G], split half and half between the two orientations.

    The halves describe one contact. They are not two observations.
    """
    place = (edges.day * n_groups + group[edges.left]) * n_groups + group[edges.right]
    return _both_ways(np.bincount(place, minlength=edges.n_days * n_groups**2).reshape(-1, n_groups, n_groups))


def _once(values: Array) -> Array:
    """Copy an array. One that only repeats values along an axis, as from ``np.broadcast_to``, is copied once along it."""
    return np.array(values[tuple(slice(None) if step else slice(1) for step in values.strides)])


def _own_copy(values: Array) -> Array:
    """Copy an array so that nobody else can change it. One that only repeats values stays small."""
    once = _once(values)
    return once if once.shape == values.shape else np.broadcast_to(once, values.shape)


def _sums_by_kind(weight: Array, first: Array) -> tuple[Array, Array]:
    """Return the total weight of each kind, and the sum of products over each two people in it, both [D, K].

    People, [D, N], are sorted by kind, and ``first`` says where each kind begins. Half of the squared total minus the
    squares would give the products too, but it can lose every digit when one weight is far above the others. Here
    nothing is subtracted, so nothing is lost and no result can be negative.
    """
    total, pairs = weight[:, first], np.zeros((len(weight), first.size))
    last = np.append(first[1:], weight.shape[1])
    for place in np.flatnonzero(last - first > 1):
        before = weight[:, first[place] : last[place]].cumsum(1)
        total[:, place] = before[:, -1]
        pairs[:, place] = (before[:, :-1] * weight[:, first[place] + 1 : last[place]]).sum(1)
    return total, pairs


@dataclass(frozen=True)
class Network:
    """People who meet in pairs, at most once a day.

    ``groups``: names. ``group``: each person's place in them, [N].
    ``present``: who is there on each day, [D, N], True or False.
    ``probability``: chance that two people who are both there meet on a day, by group, [G, G].
    ``persistence``: chance that a pair repeats what it did the day before, whether it met or not. Otherwise it draws
    afresh. A pair starts afresh after a day on which either was absent. This makes contacts repeat and does not
    change how many are expected.
    ``activity``: one positive weight per person, [N]. Each multiplies the odds of a fresh contact. Default: all ones.

    Pairs do not affect each other. There is no limit on a person's contacts, no space, and no personal taste for a
    group. Days hold no order of events and no durations.
    """

    groups: tuple[str, ...]
    group: Array
    present: Array
    probability: Array
    persistence: float = 0.0
    _: KW_ONLY
    activity: Array | None = None

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        groups, group, present = tuple(self.groups), np.array(self.group), _own_copy(np.asarray(self.present))
        probability = np.array(self.probability, float)
        size = len(groups)
        if not size or len(set(groups)) != size:
            raise ValueError("groups needs unique names")
        if group.ndim != 1 or not group.size or group.dtype.kind not in "iu" or np.any((group < 0) | (group >= size)):
            raise ValueError("group needs the place of each person's group in groups")
        if present.dtype != bool or present.ndim != 2 or not len(present) or present.shape[1] != group.size:
            raise ValueError("present must be True or False for each day and person, [D, N]")
        if probability.shape != (size, size) or not np.all((probability >= 0) & (probability <= 1)):
            raise ValueError("probability must lie in [0, 1] for each pair of groups, [G, G]")
        # Exactly, because uneven activity can turn a tiny difference into a large one.
        if not np.array_equal(probability, probability.T):
            raise ValueError("probability must be exactly symmetric, because a contact has no direction")
        if not 0 <= self.persistence <= 1:
            raise ValueError("persistence must lie in [0, 1]")
        for name, value in {"groups": groups, "group": group, "present": present, "probability": probability}.items():
            object.__setattr__(self, name, value)
        if self.activity is not None:
            activity = np.array(self.activity, float)
            if activity.shape != group.shape or not np.all((activity > 0) & np.isfinite(activity)):
                raise ValueError("activity needs one positive, finite weight per person")
            object.__setattr__(self, "activity", activity)

    def __getstate__(self) -> dict[str, Any]:
        """Send attendance that only repeats to another process as it is held, and not written out for every person and day."""
        return {name: value for name, value in self.__dict__.items() if name != "_effort"} | {"present": (_once(self.present), self.present.shape)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Take it back."""
        once, shape = state["present"]
        self.__dict__.update(state | {"present": once if once.shape == shape else np.broadcast_to(once, shape)})

    @cached_property
    def _effort(self) -> Array | None:
        """Return the logarithm of each person's activity, [N], or None if all have an activity of 1."""
        return None if self.activity is None or np.all(self.activity == 1) else np.log(self.activity)

    def chance(self, left: Array, right: Array) -> Array:
        """Return the chance of a fresh contact on a day when both are there, for people ``left`` and ``right``."""
        groups = self.group[left], self.group[right]
        effort = self._effort
        if effort is None:
            chance: Array = self.probability[groups]
            return chance
        # The same numbers either way. Which is faster depends on whether there are more pairs of groups or of people.
        few_groups = self.probability.size < np.broadcast(left, right).size
        odds = logit(self.probability)[groups] if few_groups else logit(self.probability[groups])
        chance = expit(odds + effort[left] + effort[right])  # Chances of 0 and 1 stay exactly that.
        return chance

    def expected(self, visibility: Array | None = None) -> Array:
        """Return expected contacts by day and pair of groups, [D, G, G], split between the two orientations.

        With ``visibility``, [D, N], count only contacts whose two people are both seen, each with their own chance.

        People of the same group and activity are added up first. So time grows with the square of the number of
        different people, and is longest if everyone differs.
        """
        weight = (self.present if visibility is None else self.present * visibility).astype(float)
        order, first = self._kinds()
        total, pairs = _sums_by_kind(weight[:, order], first)
        one, size = order[first], len(self.groups)
        group = self.group[one]
        bounds = np.searchsorted(group, np.arange(size + 1))  # Kinds are sorted by group, so each group is one slice.
        counts = np.zeros((len(weight), size, size))
        rows = max(1, BLOCK_PAIRS // one.size)
        for start in range(0, one.size, rows):
            stop = min(start + rows, one.size)
            chance = self.chance(one[start:stop, None], one[start:])
            itself = pairs[:, start:stop] * chance.diagonal()
            chance[:, : stop - start] = np.triu(chance[:, : stop - start], 1)  # Two different kinds, each pair once.
            near, place = np.unique(group[start:stop], return_index=True)
            counts[:, near, near] += np.add.reduceat(itself, place, axis=1)
            for other in range(near[0], size):
                columns = slice(max(bounds[other], start), bounds[other + 1])
                if columns.start < columns.stop:
                    # Not a matrix product, because its last digits can depend on the number of threads.
                    met = np.einsum("kl,dl->dk", chance[:, columns.start - start : columns.stop - start], total[:, columns])
                    counts[:, near, other] += np.add.reduceat(met * total[:, start:stop], place, axis=1)
        return _both_ways(counts)

    def _kinds(self) -> tuple[Array, Array]:
        """Sort people by group and activity, [N], and return where each kind of equal people begins, [K]."""
        activity = np.ones(self.group.size) if self.activity is None else self.activity
        order = np.lexsort((activity, self.group))
        new = np.ones(order.size, bool)
        new[1:] = (self.group[order[1:]] != self.group[order[:-1]]) | (activity[order[1:]] != activity[order[:-1]])
        return order, np.flatnonzero(new)

    def draw(self, generator: Generator, block: int = BLOCK_PAIRS) -> DailyEdges:
        """Draw every contact.

        Each pair uses one random number on each day, in a fixed order, even when someone is absent. So ``block``, the
        number of pairs worked on at once, does not change the result. Time grows with the square of the number of
        people. Memory grows with the contacts and ``block``.
        """
        n_days, n_people = self.present.shape
        whole = list(self._pairs(block)) if self._first_pairs()[-1] <= block else None
        absent = np.zeros(n_people, bool)
        met, found = np.zeros(0, int), []
        for day, here in enumerate(self.present):
            stayed = here & (self.present[day - 1] if day else absent)
            today = [np.zeros(0, int)]
            for start, left, right, chance in whole or self._pairs(block):
                before = np.zeros(left.size, bool)
                before[met[slice(*np.searchsorted(met, (start, start + left.size)))] - start] = True
                repeat = np.where(stayed[left] & stayed[right], self.persistence, 0)
                contact = generator.random(left.size) < repeat * before + (1 - repeat) * chance
                today.append(start + np.flatnonzero(contact & here[left] & here[right]))
            met = np.concatenate(today)
            found.append(met)
        left, right = self._people(np.concatenate(found))
        return DailyEdges(np.repeat(np.arange(n_days), [len(pairs) for pairs in found]), left, right, n_days=n_days, n_people=n_people)

    def _first_pairs(self) -> Array:
        """Return the number of the first pair in which each person is on the left, [N]. The last is the number of pairs."""
        size = self.group.size
        person = np.arange(size)
        first: Array = person * (2 * size - person - 1) // 2
        return first

    def _people(self, pair: Array) -> tuple[Array, Array]:
        """Return the two people of each numbered pair. Pairs run (0, 1), (0, 2), ..., (1, 2), ..."""
        first = self._first_pairs()
        left = np.searchsorted(first, pair, side="right") - 1
        return left, pair - first[left] + left + 1

    def _pairs(self, block: int) -> Iterator[tuple[int, Array, Array, Array]]:
        """Yield blocks of pairs: the number of the first, the people on each side, and the chance of a fresh contact."""
        first = self._first_pairs()
        for start in range(0, first[-1], block):
            stop = min(start + block, first[-1])
            left = np.repeat(np.arange(first.size - 1), np.diff(np.clip(first, start, stop)))
            right = np.arange(start, stop) - first[left] + left + 1
            yield start, left, right, self.chance(left, right)
