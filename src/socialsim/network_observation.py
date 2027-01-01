"""How contacts in a network are recorded, when both people must be seen."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from socialsim.arrays import Array, Generator, Settings, own
from socialsim.network import DailyEdges, Network, check_seen, count_by_group, edge_codes
from socialsim.observe import Pipeline, check_strata
from socialsim.world import Groups


@dataclass(frozen=True)
class NetworkDraw:
    """One simulated network and its records.

    ``latent`` holds every contact and ``recorded`` those that were recorded. ``visible``, [D, N], says who was seen on
    each day, whether or not they met anyone. ``valid_day``, [D], is False when people were there and none was seen. A
    valid day can have no contacts.
    """

    latent: DailyEdges
    recorded: DailyEdges
    visible: Array
    valid_day: Array

    def __post_init__(self) -> None:
        """Refuse records that do not belong to these contacts."""
        latent, recorded = self.latent, self.recorded
        if (latent.n_days, latent.n_people) != (recorded.n_days, recorded.n_people):
            raise ValueError("records and contacts must cover the same days and people")
        check_seen(self.recorded, self.visible)
        if self.valid_day.shape != (self.latent.n_days,) or not np.all(
            np.isin(edge_codes(self.recorded), edge_codes(self.latent), assume_unique=True)
        ):
            raise ValueError("records must come from the contacts, with one entry of valid_day for each day")


@dataclass(frozen=True)
class NetworkCell(Settings):
    """One condition for an experiment: a network, and how it is recorded.

    ``visibility``: chance that each person is seen on each day when present, [D, N]. It is drawn once per person and
    day, so a person who is not seen loses all of that day's contacts at once. Zeros for a whole day are an outage.
    ``pipeline``: what happens to a contact between two people who are both seen. It can lose contacts, with a chance
    that depends on the two groups and the day. It cannot change or lose a label, or treat the two directions
    differently, because a contact has none.

    Losing a record never changes who meets later.
    """

    network: Network
    visibility: Array
    pipeline: Pipeline = field(default_factory=Pipeline)

    def __post_init__(self) -> None:
        """Refuse impossible values, and pipelines that a contact without a direction cannot go through."""
        visibility = own(self.visibility, float)
        if visibility.shape != self.network.present.shape or not np.all((visibility >= 0) & (visibility <= 1)):
            raise ValueError("visibility must lie in [0, 1] for each day and person, [D, N]")
        object.__setattr__(self, "visibility", visibility)
        if not np.array_equal(self._kept, self._kept.swapaxes(1, 2)):
            raise ValueError("a network needs exactly the same chance of recording in both directions")

    @cached_property
    def _kept(self) -> Array:
        """Chance that a contact between two people who are both seen is recorded, [D, G, G]."""
        size = len(self.network.groups)
        kernel = self.pipeline.kernel(size, size)
        check_strata(kernel, len(self.network.present))
        one, other = np.indices((size, size))
        kept = kernel[:, one, other, one, other]
        if np.any(kernel.sum((3, 4)) > kept):
            raise ValueError("a network needs a pipeline that loses contacts and leaves labels alone")
        everywhere: Array = np.broadcast_to(kept, (len(self.network.present), size, size))
        return everywhere

    @property
    def groups(self) -> Groups:
        """Names of the groups, the same on each side."""
        return Groups(self.network.groups, self.network.groups)

    def truth(self) -> Array:
        """Return expected contacts, [D, G, G], split half and half between the two orientations."""
        return self.network.expected()

    def recorded(self) -> Array:
        """Return expected records, in the same form. People are seen or not independently of each other."""
        expected: Array = self.network.expected(self.visibility) * self._kept
        return expected

    def draw(self, generator: Generator) -> Array:
        """Return one random set of records, in the same form."""
        return count_by_group(self.draw_edges(generator).recorded, self.network.group, len(self.network.groups))

    def draw_edges(self, generator: Generator) -> NetworkDraw:
        """Draw every contact, then who was seen, then which contacts were recorded.

        In this order nothing about recording can change who met.
        """
        latent, present, group = self.network.draw(generator), self.network.present, self.network.group
        visible = present & (generator.random(present.shape) < self.visibility)
        day, left, right = latent.day, latent.left, latent.right
        kept = generator.random(day.size) < self._kept[day, group[left], group[right]]
        kept &= visible[day, left] & visible[day, right]
        recorded = DailyEdges(day[kept], left[kept], right[kept], n_days=latent.n_days, n_people=latent.n_people)
        return NetworkDraw(latent, recorded, visible, visible.any(1) | ~present.any(1))
