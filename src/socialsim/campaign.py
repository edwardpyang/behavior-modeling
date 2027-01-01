"""How something people pass on, such as a post or an offer, spreads when it may take several exposures."""

from dataclasses import KW_ONLY, dataclass
from typing import NamedTuple

import numpy as np

from socialsim.arrays import Array, Generator, Settings, own
from socialsim.epidemic import NEVER
from socialsim.estimate import NEWTON_STEPS, NEWTON_TOLERANCE
from socialsim.network import DailyEdges, Network, check_seen

MOST_EXPOSURES = 200  # Responses made by ``repeated_response`` stay the same after this many exposures.
LARGEST_STEP = 1.0  # For each coefficient in one step of a fit.
FLATTEST = 20.0  # A trend beyond this has run off to infinity.


def repeated_response(first: float, trend: float = 0.0, exposures: int = MOST_EXPOSURES) -> Array:
    """Return the chance of taking something up at each exposure, [K], for people who have not done so before.

    The hazard ``-log(1 - chance)`` of exposure ``k`` is that of the first one times ``k ** trend``. With a trend of 0 every
    exposure works alike. Above 0 people need several, and below 0 they lose interest.
    """
    if not 0 < first < 1 or not np.isfinite(trend) or exposures < 1:
        raise ValueError("first must lie between 0 and 1, trend must be a number, and exposures at least 1")
    response: Array = -np.expm1(np.log1p(-first) * np.arange(1, exposures + 1) ** float(trend))
    return response


class CampaignDraw(NamedTuple):
    """One simulated campaign, with one entry per person, [N] each.

    ``taken``: the day on which each person took it up, or ``NEVER``. ``source``: the person whose showing did it, or
    ``NEVER`` for those who started it, took it up after an ad, or never did.
    ``contacts``: how often, by the records, each person met someone who was showing it, up to the contact that made them
    take it up. ``noticed``: how many exposures worked on the person, ads included, up to then.
    Both are 0 for people who started it.
    """

    taken: Array
    source: Array
    contacts: Array
    noticed: Array


@dataclass(frozen=True)
class Campaign(Settings):
    """Something that starts with ``starters``, so many people at random or these people by number, and is passed on.

    Whoever has taken it up shows it to everyone they meet in ``network`` from the next day on. Each such contact is an
    exposure of the other person, and repeated contacts with one person count each time.

    - ``response``, [K]: the chance that a person takes it up at their first, second, ... exposure, if not before. Later ones
      are like the last. See ``repeated_response``.
    - ``willingness``, [N]: multiplies the hazard of each person. 0 is someone who never takes it up.
    - ``ads``, [D]: the chance that an ad reaches each person who is there on each day. It is an exposure like any other.
    - ``attention``: the chance that a contact with someone who shows it is noticed. Others are no exposure.
    - ``recorded``: the chance that records hold a contact with someone who shows it. The one that makes a person take it up
      is always known. This changes only ``CampaignDraw.contacts``.
    - ``shows``: for how many days people show it, or None for as long as the network lasts.

    Nobody gives it up, or changes whom they meet because of it.
    """

    network: Network
    response: Array
    starters: int | Array = 1
    _: KW_ONLY
    willingness: Array | None = None
    ads: Array | None = None
    attention: float = 1.0
    recorded: float = 1.0
    shows: int | None = None

    def __post_init__(self) -> None:
        """Refuse impossible values."""
        days, size = self.network.present.shape
        response = own(self.response, float)
        if response.ndim != 1 or not response.size or not np.all((response >= 0) & (response <= 1)):
            raise ValueError("response needs a chance for each exposure, [K]")
        object.__setattr__(self, "response", response)
        for name, length, most in (("willingness", size, np.inf), ("ads", days, 1)):
            values = getattr(self, name)
            if values is not None:
                values = own(values, float)
                if values.shape != (length,) or not np.all((values >= 0) & np.isfinite(values) & (values <= most)):
                    raise ValueError(f"{name} needs {length} numbers of at least 0, and ads are chances: got shape {values.shape}")
                object.__setattr__(self, name, values)
        if not (0 <= self.attention <= 1 and 0 <= self.recorded <= 1):
            raise ValueError("attention and recorded must lie in [0, 1]")
        if self.shows is not None and self.shows < 1:
            raise ValueError("shows must be at least 1 day, or None")
        if isinstance(self.starters, int | np.integer):
            if not 0 <= self.starters <= size:
                raise ValueError("starters must be from 0 to the number of people")
            return
        people = own(self.starters)
        if people.ndim != 1 or not people.size or people.dtype.kind not in "iu" or np.any((people < 0) | (people >= size)):
            raise ValueError("starters needs the numbers of people, from 0 to one less than there are")
        if len(np.unique(people)) != people.size:
            raise ValueError("starters names someone twice")
        object.__setattr__(self, "starters", people)

    def draw(self, generator: Generator) -> CampaignDraw:
        """Draw who meets whom, and then who takes it up. So the campaign cannot change who meets."""
        return self.spread(self.network.draw(generator), generator)

    def spread(self, edges: DailyEdges, generator: Generator) -> CampaignDraw:
        """Draw who takes it up when these are the contacts. They can come from real records of the people in ``network``."""
        days, size = self.network.present.shape
        check_seen(edges, self.network.present)
        bounds = np.searchsorted(edges.day, np.arange(days + 1))
        found = CampaignDraw(np.full(size, NEVER), np.full(size, NEVER), np.zeros(size, int), np.zeros(size, int))
        first = self.starters
        found.taken[generator.choice(size, first, replace=False) if isinstance(first, int | np.integer) else first] = 0
        for day in range(days):
            today = slice(bounds[day], bounds[day + 1])
            person, source = self._shown(day, edges.left[today], edges.right[today], found.taken)
            if self.ads is not None:
                reached = np.flatnonzero((generator.random(size) < self.ads[day]) & self.network.present[day] & (found.taken == NEVER))
                person, source = np.r_[person, reached], np.r_[source, np.full(reached.size, NEVER)]
            self._expose(day, person, source, found, generator)
        return found

    def _shown(self, day: int, left: Array, right: Array, taken: Array) -> tuple[Array, Array]:
        """Return each contact in which someone shows it to a person who has not taken it up: that person, and who shows it."""
        has = taken != NEVER
        showing = has & (taken < day)
        if self.shows is not None:
            showing &= day - taken <= self.shows
        person, source = np.r_[left, right], np.r_[right, left]
        counts = showing[source] & ~has[person]
        return person[counts], source[counts]

    def _expose(self, day: int, person: Array, source: Array, found: CampaignDraw, generator: Generator) -> None:
        """Go through the exposures of a day, those of one person in random order, and note who takes it up."""
        if not person.size:
            return
        order = np.lexsort((generator.random(person.size), person))
        person, source = person[order], source[order]
        from_contact = source != NEVER
        works = ~from_contact | (generator.random(person.size) < self.attention)
        begins = np.flatnonzero(np.r_[True, person[1:] != person[:-1]])
        which = np.repeat(np.arange(begins.size), np.diff(begins, append=person.size))

        def counted(events: Array) -> Array:
            """Count events of each person, up to and with each row."""
            total = np.r_[0, events.cumsum()]
            counts: Array = total[1:] - total[begins][which]
            return counts

        noticed = found.noticed[person] + counted(works)
        chance = self.response[np.clip(noticed, 1, self.response.size) - 1]
        if self.willingness is not None:
            chance = 1 - (1 - chance) ** self.willingness[person]
        takes = works & (generator.random(person.size) < chance)
        known = from_contact & (takes | (generator.random(person.size) < self.recorded))
        contacts = found.contacts[person] + counted(known)
        # Each person's last row of the day: the one at which they take it up, or else the last of all.
        rows = np.arange(person.size)
        last = np.minimum(np.minimum.reduceat(np.where(takes, rows, person.size), begins), np.append(begins[1:], person.size) - 1)
        who, took = person[last], takes[last]
        found.contacts[who], found.noticed[who] = contacts[last], noticed[last]
        found.taken[who[took]], found.source[who[took]] = day, source[last][took]


def share_reached(draw: CampaignDraw) -> float:
    """Return the share of people who took it up, those who started it included."""
    return float((draw.taken != NEVER).mean())


class ExposureTable(NamedTuple):
    """People by number of contacts with someone who showed it, [S, K] each, for S kinds of people.

    ``exposed``: how many had a first, second, ... contact without having taken it up. ``took``: how many of them took it up
    at that contact. People who started it have none.
    """

    exposed: Array
    took: Array


def exposure_table(draw: CampaignDraw, kind: Array | None = None, kinds: int = 1) -> ExposureTable:
    """Count people by contact. ``kind``, [N], is a number from 0 to ``kinds - 1`` for each person, or everyone is alike.

    Someone who takes it up after an ad is followed until then, and does not count as taking it up at a contact.
    """
    kind = np.zeros(draw.contacts.size, int) if kind is None else np.asarray(kind)
    if kind.shape != draw.contacts.shape or kind.dtype.kind not in "iu" or np.any((kind < 0) | (kind >= kinds)):
        raise ValueError("kind needs a whole number from 0 to kinds - 1 for each person")
    most = int(draw.contacts.max(initial=0))

    def table(people: Array) -> Array:
        counts: Array = np.bincount(kind[people] * (most + 1) + draw.contacts[people], minlength=kinds * (most + 1)).reshape(kinds, most + 1)
        return counts

    last, took = table(np.ones(kind.size, bool)), table(draw.source != NEVER)
    return ExposureTable(last[:, ::-1].cumsum(1)[:, ::-1][:, 1:], took[:, 1:])


class Trend(NamedTuple):
    """How the chance of taking it up changes with repeated contacts: the ``trend`` of ``repeated_response``, and its error."""

    trend: float
    se: float


NO_TREND = Trend(np.nan, np.nan)


def fit_trend(table: ExposureTable) -> Trend:
    """Estimate the trend by maximum likelihood, with a level of its own for each kind of people.

    The model has one trend for everyone, and people of one kind are alike. If they are not, those who are willing take it
    up early and the others remain, which looks like losing interest. Returns ``NO_TREND`` if there is no finite estimate,
    as when everyone who took it up did so at their first contact.
    """
    exposed, took = (np.asarray(part, float) for part in table)
    some = took.sum(1) > 0
    exposed, took = exposed[some], took[some]
    if not took.size or not took[:, 1:].any():
        return NO_TREND
    kinds, used = took.shape[0], exposed > 0
    row, column = np.nonzero(used)
    design = np.column_stack([np.eye(kinds)[row], np.log(column + 1.0)])
    exposed, took = exposed[used], took[used]
    share = np.bincount(row, took, kinds) / np.bincount(row, exposed, kinds)
    at = np.r_[np.log(-np.log1p(-np.minimum(share, 0.99))), 0.0]
    for _ in range(NEWTON_STEPS):
        hazard = np.exp(np.minimum(design @ at, 30))
        chance = np.maximum(-np.expm1(-hazard), 1e-300)
        weight = hazard**2 * np.exp(-hazard) / chance  # Information of one person about the log of the hazard.
        score = design.T @ (took * hazard / chance - exposed * hazard)
        information = design.T @ (design * (exposed * weight)[:, None])
        try:
            step = np.linalg.solve(information, score)
        except np.linalg.LinAlgError:
            return NO_TREND
        at = at + step * min(1.0, LARGEST_STEP / max(np.abs(step).max(), 1e-300))
        if not np.all(np.isfinite(at)) or abs(at[-1]) > FLATTEST:
            return NO_TREND
        if np.abs(step).max() < NEWTON_TOLERANCE:
            return Trend(float(at[-1]), float(np.linalg.inv(information)[-1, -1] ** 0.5))
    return NO_TREND
