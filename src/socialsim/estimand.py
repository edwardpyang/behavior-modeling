"""What a study wants to know. Every experiment must name one."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from socialsim.arrays import Array
from socialsim.estimate import mantel_haenszel_ratio


@dataclass(frozen=True)
class Scheme:
    """Recode fine groups into coarser ones after simulation. Unlisted groups are dropped."""

    name: str
    mapping: Mapping[str, Sequence[str]]

    @property
    def groups(self) -> tuple[str, ...]:
        """Names of the coarse groups."""
        return tuple(self.mapping)

    def apply(self, counts: Array, groups: Sequence[str]) -> Array:
        """Recode actors and targets alike."""
        members = [member for fine in self.mapping.values() for member in fine]
        if len(set(members)) != len(members):
            raise ValueError(f"scheme {self.name!r} puts a group in two categories")
        if unknown := set(members) - set(groups):
            raise ValueError(f"scheme {self.name!r} uses unknown groups {sorted(unknown)}")
        matrix = np.array([[group in fine for group in groups] for fine in self.mapping.values()], float)
        recoded: Array = np.einsum("ci,sij,dj->scd", matrix, counts, matrix)
        return recoded


@dataclass(frozen=True)
class OddsRatio:
    """Within-stratum odds that the actor is ``actor``, for ``target`` against other targets.

    ``versus``: target groups to compare with. Default: all others.
    ``actors_counted``: actor groups allowed in the table. Default: all. Leaving groups out asks a
    different question, so it belongs here and not in the estimator.
    ``scheme``: optional recoding, applied first.
    """

    actor: str
    target: str
    versus: tuple[str, ...] | None = None
    actors_counted: tuple[str, ...] | None = None
    scheme: Scheme | None = None

    def tables(self, counts: Array, groups: Sequence[str]) -> Array:
        """Return [S, 2, 2] tables: target then versus, by actor then the other counted actors."""
        if self.scheme is not None:
            counts, groups = self.scheme.apply(counts, groups), self.scheme.groups
        names = list(groups)
        versus = [name for name in names if name != self.target] if self.versus is None else list(self.versus)
        counted = names if self.actors_counted is None else list(self.actors_counted)
        if unknown := {self.actor, self.target, *versus, *counted} - set(names):
            raise ValueError(f"unknown group {sorted(unknown)}; have {names}")
        if self.target in versus:
            raise ValueError("target cannot also be in versus")
        if self.actor not in counted:
            raise ValueError("actor must be in actors_counted")
        others = [name for name in counted if name != self.actor]
        if not others or not versus:
            raise ValueError("nothing to compare with")

        def total(actors: list[str], targets: list[str]) -> Array:
            rows = counts[:, [names.index(name) for name in actors]]
            return rows[:, :, [names.index(name) for name in targets]].sum((1, 2))

        cells = [total(actors, targets) for targets in ([self.target], versus) for actors in ([self.actor], others)]
        return np.stack(cells, -1).reshape(-1, 2, 2)

    def value(self, expected: Array, groups: Sequence[str]) -> float:
        """Return the Mantel-Haenszel ratio of *expected* counts.

        It equals the common odds ratio when strata agree. When they differ it is a weighted summary, and
        the weights depend on which counts are passed in.
        """
        return mantel_haenszel_ratio(self.tables(expected, groups))
