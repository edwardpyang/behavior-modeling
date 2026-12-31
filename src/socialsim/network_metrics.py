"""What records of contacts say about mixing between groups, and about people and pairs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from socialsim.arrays import Array
from socialsim.estimate import Scale
from socialsim.fraction import Fractions, Measurement
from socialsim.network import DailyEdges, check_seen, edge_codes
from socialsim.world import Groups


def _share(part: Array, whole: Array) -> Array:
    """Divide, or return NaN where there is nothing to divide by."""
    share: Array = np.divide(part, whole, out=np.full(np.shape(whole), np.nan), where=np.asarray(whole) > 0)
    return share


def pooled_share(fractions: Fractions) -> Measurement:
    """Estimate one share and leave its error and p-value unknown, because contacts can depend on each other.

    There is no estimate from a share of 0 or 1, or from no contacts.
    """
    if not isinstance(fractions, Fractions) or fractions.events.shape != (1, 1) or not fractions.part:
        raise TypeError("pooled_share needs one share, such as SameGroupShare")
    share = float(_share(fractions.events, fractions.out_of)[0, 0])
    return Measurement(Scale.LOGIT.apply(share) if 0 < share < 1 else np.nan, np.nan, np.nan, Scale.LOGIT)


@dataclass(frozen=True)
class SameGroupShare:
    """Share of contacts between two people of the same group, over all days together.

    Days with more contacts count for more, so this is not the average of daily shares. The default estimator gives no
    error. ``standardized`` gives one that takes contacts as independent, which is naive when pairs repeat, people are
    missed for a whole day, or people differ.
    """

    @property
    def measure(self) -> str:
        """What the number is."""
        return "same-group share"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOGIT

    @property
    def estimator(self) -> Callable[[Fractions], Measurement]:
        """The estimator to use unless another is named."""
        return pooled_share

    def tables(self, counts: Array, groups: Groups) -> Fractions:
        """Return contacts within a group and all contacts, [1, 1] each, from [D, G, G] counts."""
        if counts.ndim != 3 or groups.actors != groups.targets:
            raise TypeError("this question needs counts by day and pair of groups, [D, G, G], with the same groups on both sides")
        within = counts.trace(axis1=1, axis2=2).sum()
        return Fractions(np.array([[within]], float), np.array([[counts.sum()]], float), np.ones(1), part=True)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the share in *expected* counts. NaN if there are none."""
        fractions = self.tables(expected, groups)
        return float(_share(fractions.events, fractions.out_of)[0, 0])


def summarize_edges(edges: DailyEdges, group: Array, present: Array, visible: Array, valid_day: Array) -> dict[str, Array]:
    """Describe contacts by person, day and pair of days. NaN means that the records cannot say.

    ``present`` and ``visible``, [D, N], and ``valid_day``, [D], must be known, True or False. If they are not, do not
    guess them. For true contacts, use ``present`` for ``visible``, and call every day valid.

    ``degree``, [D, N]: contacts per person. It is 0 for someone who was seen and met nobody.
    ``contacts``, [D], and ``same_group_share``, [D].
    ``prior``, [D-1]: the pairs with a contact on one day whose two people were also seen on the next.
    ``returned``, [D-1]: how many of those met again on the next day. ``repeat_share``, [D-1]: their share.
    Nothing is compared across an invalid day.
    """
    if any(values.dtype != bool for values in (present, visible, valid_day)):
        raise ValueError("present, visible and valid_day must be True or False")
    if valid_day.shape != (edges.n_days,) or group.shape != (edges.n_people,) or present.shape != visible.shape:
        raise ValueError("present, visible, valid_day and group must cover the days and people of the contacts")
    seen = present & visible
    check_seen(edges, seen)
    day, left, right = edges.day, edges.left, edges.right
    person = np.r_[day * edges.n_people + left, day * edges.n_people + right]
    degree = np.bincount(person, minlength=seen.size).reshape(seen.shape)
    contacts = np.bincount(day, minlength=edges.n_days)
    same = np.bincount(day[group[left] == group[right]], minlength=edges.n_days)

    codes = edge_codes(edges)
    early = day < edges.n_days - 1
    day, left, right, codes = day[early], left[early], right[early], codes[early]
    again = seen[day + 1, left] & seen[day + 1, right]
    returns = np.isin(codes + edges.n_people**2, edge_codes(edges), assume_unique=True)
    prior, returned = (np.bincount(day[which], minlength=edges.n_days - 1) for which in (again, returns))

    both = valid_day[:-1] & valid_day[1:]
    prior, returned = np.where(both, prior, np.nan), np.where(both, returned, np.nan)
    contacts = np.where(valid_day, contacts, np.nan)
    return {
        "degree": np.where(seen & valid_day[:, None], degree, np.nan),
        "contacts": contacts,
        "same_group_share": _share(same, contacts),
        "prior": prior,
        "returned": returned,
        "repeat_share": _share(returned, prior),
    }
