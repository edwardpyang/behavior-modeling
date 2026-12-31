"""What records of contacts say about mixing between groups, and about people and pairs."""

import numpy as np

from socialsim.arrays import Array
from socialsim.network import DailyEdges, check_seen, edge_codes


def _share(part: Array, whole: Array) -> Array:
    """Divide, or return NaN where there is nothing to divide by."""
    share: Array = np.divide(part, whole, out=np.full(np.shape(whole), np.nan), where=np.asarray(whole) > 0)
    return share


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
    returns = np.isin(codes + edges.n_people**2, edge_codes(edges))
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
