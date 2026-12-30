"""Ground truth: who is present, and how often each kind of pair has an event."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from socialsim.arrays import Array


@dataclass(frozen=True)
class World:
    """Expected true events by stratum, actor group and target group.

    ``expected[s, i, j] = intensity[s] * actors[s, i] * targets[s, j] * affinity[i, j]``

    ``actors`` and ``targets`` describe exposure: who is available in each stratum. ``affinity`` is
    everything that ties particular groups together beyond exposure. All ones means no association
    within any stratum, which is the null hypothesis. ``zones`` says which strata share the same people
    (see ``AgentEngine``); by default each stratum has its own.
    """

    groups: tuple[str, ...]
    intensity: Array
    actors: Array
    targets: Array
    affinity: Array
    zones: Array

    @classmethod
    def create(
        cls,
        groups: Sequence[str],
        intensity: ArrayLike,
        actors: ArrayLike,
        targets: ArrayLike,
        affinity: ArrayLike | None = None,
        zones: ArrayLike | None = None,
    ) -> Self:
        """Validate and broadcast the inputs. ``actors`` and ``targets`` may be one row for all strata."""
        size = len(groups)
        if len(set(groups)) != size:
            raise ValueError("group names must be unique")
        rate = np.atleast_1d(np.asarray(intensity, float))
        strata = rate.size
        world = cls(
            groups=tuple(groups),
            intensity=rate,
            actors=np.broadcast_to(np.asarray(actors, float), (strata, size)).copy(),
            targets=np.broadcast_to(np.asarray(targets, float), (strata, size)).copy(),
            affinity=np.ones((size, size)) if affinity is None else np.array(affinity, float),
            zones=np.arange(strata) if zones is None else np.array(zones, int),
        )
        if world.affinity.shape != (size, size):
            raise ValueError(f"affinity must have shape {(size, size)}")
        if world.zones.shape != (strata,):
            raise ValueError(f"zones must have shape {(strata,)}")
        for name in ("intensity", "actors", "targets", "affinity"):
            values = getattr(world, name)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        return world

    @classmethod
    def null_from_counts(cls, groups: Sequence[str], counts: ArrayLike, zones: ArrayLike | None = None) -> Self:
        """Build a no-association world with the same stratum margins as a real [S, G, G] table."""
        table = np.asarray(counts, float)
        total = table.sum((1, 2))
        keep = total > 0
        table, total = table[keep], total[keep]
        kept_zones = None if zones is None else np.asarray(zones)[keep]
        return cls.create(groups, total, table.sum(2) / total[:, None], table.sum(1) / total[:, None], zones=kept_zones)

    @property
    def n_strata(self) -> int:
        """Number of strata."""
        return self.intensity.size

    def index(self, group: str) -> int:
        """Return a group's position, or raise if it does not exist."""
        if group not in self.groups:
            raise ValueError(f"unknown group {group!r}; have {self.groups}")
        return self.groups.index(group)

    def with_affinity(self, affinity: ArrayLike) -> Self:
        """Return the same exposure with different ties between groups."""
        return self.create(self.groups, self.intensity, self.actors, self.targets, affinity, self.zones)

    def with_odds_ratio(self, actor: str, target: str, value: float, *, hold_target_totals: bool = False) -> Self:
        """Multiply one pair's affinity, which multiplies its odds ratio against all other pairs.

        By default this adds or removes events of that pair, so the target group's total changes too. Set
        ``hold_target_totals`` to keep each stratum's expected events per target group as they are and change
        only who the actors are. Use it for power at a fixed sample size; otherwise a larger odds ratio also
        brings more data.
        """
        affinity = self.affinity.copy()
        affinity[self.index(actor), self.index(target)] *= value
        changed = self.with_affinity(affinity)
        return changed._with_target_totals(self.expected().sum(1)) if hold_target_totals else changed

    def _with_target_totals(self, totals: Array) -> Self:
        """Rescale ``targets`` so that expected events are ``totals``, [S, G]. Odds ratios do not change."""
        current = self.expected().sum(1)
        if np.any((current == 0) & (totals > 0)):
            raise ValueError("cannot hold target totals: a stratum has no actors left for one of its target groups")
        scale = np.divide(totals, current, out=np.ones_like(current), where=current > 0)
        return replace(self, targets=self.targets * scale)

    def scaled(self, factor: float) -> Self:
        """Return the same world with every event ``factor`` times as frequent."""
        return replace(self, intensity=self.intensity * factor)

    def expected(self) -> Array:
        """Return expected true events, [S, G, G]."""
        events: Array = np.einsum("s,si,sj,ij->sij", self.intensity, self.actors, self.targets, self.affinity)
        return events
