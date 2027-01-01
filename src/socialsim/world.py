"""Ground truth: who is present, and how often each kind of pair has an event."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from socialsim.arrays import Array, Settings


class Groups(NamedTuple):
    """Category names for each side of an event. The two sides may differ."""

    actors: tuple[str, ...]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class World(Settings):
    """Expected true events by stratum, actor group and target group.

    ``expected[s, i, j] = intensity[s] * actors[s, i] * targets[s, j] * affinity[i, j]``

    ``actors`` and ``targets`` describe exposure: who is available in each stratum. ``affinity`` is
    everything that ties particular groups together beyond exposure. All ones means no association
    within any stratum, which is the null hypothesis. It is ``[I, J]`` for ties that hold everywhere, or
    ``[S, I, J]`` for ties that differ between strata. ``zones`` says which strata share the same people
    (see ``AgentEngine``); by default each stratum has its own.

    The sides need not be people. An actor "group" can be an outcome, such as referred or not referred.
    """

    groups: Groups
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
        *,
        target_groups: Sequence[str] | None = None,
    ) -> Self:
        """Validate and broadcast the inputs. ``actors`` and ``targets`` may be one row for all strata.

        ``groups`` names both sides, or only the actors when ``target_groups`` is given.
        """
        names = Groups(tuple(groups), tuple(groups if target_groups is None else target_groups))
        if any(len(set(side)) != len(side) for side in names):
            raise ValueError("group names must be unique on each side")
        shape = len(names.actors), len(names.targets)
        rate = np.atleast_1d(np.asarray(intensity, float))
        strata = rate.size
        world = cls(
            groups=names,
            intensity=rate,
            actors=np.broadcast_to(np.asarray(actors, float), (strata, shape[0])).copy(),
            targets=np.broadcast_to(np.asarray(targets, float), (strata, shape[1])).copy(),
            affinity=np.ones(shape) if affinity is None else np.array(affinity, float),
            zones=np.arange(strata) if zones is None else np.array(zones, int),
        )
        if world.affinity.shape not in (shape, (strata, *shape)):
            raise ValueError(f"affinity must have shape {shape} or {(strata, *shape)}")
        if world.zones.shape != (strata,):
            raise ValueError(f"zones must have shape {(strata,)}")
        for name in ("intensity", "actors", "targets", "affinity"):
            values = getattr(world, name)
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        return world

    @classmethod
    def null_from_counts(
        cls, groups: Sequence[str], counts: ArrayLike, zones: ArrayLike | None = None, *, target_groups: Sequence[str] | None = None
    ) -> Self:
        """Build a no-association world with the same stratum margins as a real [S, I, J] table."""
        table = np.asarray(counts, float)
        total = table.sum((1, 2))
        keep = total > 0
        table, total = table[keep], total[keep]
        kept_zones = None if zones is None else np.asarray(zones)[keep]
        actors, targets = table.sum(2) / total[:, None], table.sum(1) / total[:, None]
        return cls.create(groups, total, actors, targets, zones=kept_zones, target_groups=target_groups)

    @property
    def n_strata(self) -> int:
        """Number of strata."""
        return self.intensity.size

    def with_affinity(self, affinity: ArrayLike) -> Self:
        """Return the same exposure with different ties between groups."""
        actors, targets = self.groups
        return self.create(actors, self.intensity, self.actors, self.targets, affinity, self.zones, target_groups=targets)

    def with_odds_ratio(self, actor: str, target: str, value: float | Array, *, hold_target_totals: bool = False) -> Self:
        """Multiply one pair's affinity, which multiplies its odds ratio against all other pairs.

        ``value`` is one number, or one for each stratum. By default this adds or removes events of that
        pair, so the target group's total changes too. Set ``hold_target_totals`` to keep each stratum's
        expected events per target group as they are and change only who the actors are. Use it for power at a
        fixed sample size; otherwise a larger odds ratio also brings more data.
        """
        if actor not in self.groups.actors or target not in self.groups.targets:
            raise ValueError(f"unknown pair {(actor, target)}; have {self.groups}")
        affinity = self.affinity.copy()
        if np.ndim(value):
            affinity = np.broadcast_to(affinity, (self.n_strata, *self.affinity.shape[-2:])).copy()
        affinity[..., self.groups.actors.index(actor), self.groups.targets.index(target)] *= value
        changed = self.with_affinity(affinity)
        return changed._with_target_totals(self.expected().sum(1)) if hold_target_totals else changed

    def _with_target_totals(self, totals: Array) -> Self:
        """Rescale ``targets`` so that expected events are ``totals``, [S, J]. Odds ratios do not change."""
        current = self.expected().sum(1)
        if np.any((current == 0) & (totals > 0)):
            raise ValueError("cannot hold target totals: a stratum has no actors left for one of its target groups")
        scale = np.divide(totals, current, out=np.ones_like(current), where=current > 0)
        return replace(self, targets=self.targets * scale)

    def scaled(self, factor: float) -> Self:
        """Return the same world with every event ``factor`` times as frequent."""
        return replace(self, intensity=self.intensity * factor)

    def expected(self) -> Array:
        """Return expected true events, [S, I, J]."""
        affinity = "sij" if self.affinity.ndim == 3 else "ij"
        events: Array = np.einsum(f"s,si,sj,{affinity}->sij", self.intensity, self.actors, self.targets, self.affinity)
        return events
