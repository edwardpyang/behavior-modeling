"""What a study wants to know. Every experiment must name one."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from socialsim.arrays import Array, Settings
from socialsim.estimate import Estimator, Scale, mantel_haenszel, mantel_haenszel_ratio
from socialsim.world import Groups


class Estimand(Protocol):
    """A question with one true value in any world."""

    @property
    def measure(self) -> str:
        """What the number is, such as "odds ratio"."""
        ...

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        ...

    @property
    def estimator(self) -> Callable[[Any], tuple[Any, ...]]:
        """The estimator to use unless another is named."""
        ...

    def tables(self, counts: Array, groups: Groups) -> Any:
        """Return what this question needs from [S, I, J] counts, in the form its estimators take."""
        ...

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the answer in *expected* counts."""
        ...


def count_events(counts: Array, groups: Groups, actors: Sequence[str], targets: Sequence[str]) -> Array:
    """Return events in each stratum between any of ``actors`` and any of ``targets``."""
    if counts.ndim != 3:
        raise TypeError("this question needs events between groups, [S, I, J], from a Cell")
    for side, used, known in (("actor", actors, groups.actors), ("target", targets, groups.targets)):
        if unknown := set(used) - set(known):
            raise ValueError(f"unknown group {sorted(unknown)} on the {side} side; have {known}")
    rows = counts[:, [groups.actors.index(name) for name in actors]]
    events: Array = rows[:, :, [groups.targets.index(name) for name in targets]].sum((1, 2))
    return events


@dataclass(frozen=True)
class Scheme:
    """Recode fine groups into coarser ones after simulation. Unlisted groups are dropped.

    It recodes both sides alike, so both must have the same groups.
    """

    name: str
    mapping: Mapping[str, Sequence[str]]

    @property
    def groups(self) -> Groups:
        """Names of the coarse groups."""
        return Groups(tuple(self.mapping), tuple(self.mapping))

    def apply(self, counts: Array, groups: Groups) -> Array:
        """Recode actors and targets alike."""
        if groups.actors != groups.targets:
            raise ValueError(f"scheme {self.name!r} needs the same groups on both sides")
        members = [member for fine in self.mapping.values() for member in fine]
        if len(set(members)) != len(members):
            raise ValueError(f"scheme {self.name!r} puts a group in two categories")
        if unknown := set(members) - set(groups.actors):
            raise ValueError(f"scheme {self.name!r} uses unknown groups {sorted(unknown)}")
        matrix = np.array([[group in fine for group in groups.actors] for fine in self.mapping.values()], float)
        recoded: Array = np.einsum("ci,sij,dj->scd", matrix, counts, matrix)
        return recoded


def _merge_strata(counts: Array, labels: Array) -> Array:
    if labels.shape != counts.shape[:1]:
        raise ValueError(f"within needs one label per stratum: got {labels.shape} for {counts.shape[0]} strata")
    names, index = np.unique(labels, return_inverse=True)
    merged = np.zeros((names.size, *counts.shape[1:]), counts.dtype)
    np.add.at(merged, index, counts)
    return merged


@dataclass(frozen=True)
class OddsRatio(Settings):
    """Within-stratum odds that the actor is ``actor``, for ``target`` against other targets.

    ``versus``: target groups to compare with. Default: all others.
    ``actors_counted``: actor groups allowed in the table. Default: all. Leaving groups out asks a
    different question, so it belongs here and not in the estimator.
    ``scheme``: optional recoding, applied first.
    ``within``: optional label for each of the world's strata. Strata that share a label are merged, so the
    comparison is within labels. Coarser comparisons ask a different question, with its own true value.
    """

    actor: str
    target: str
    versus: tuple[str, ...] | None = None
    actors_counted: tuple[str, ...] | None = None
    scheme: Scheme | None = None
    within: Array | None = field(default=None, compare=False)

    @property
    def measure(self) -> str:
        """What the number is."""
        return "odds ratio"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Estimator:
        """The estimator to use unless another is named."""
        return mantel_haenszel

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return [S, 2, 2] tables: target then versus, by actor then the other counted actors."""
        if self.scheme is not None:
            counts, groups = self.scheme.apply(counts, groups), self.scheme.groups
        if self.within is not None:
            counts = _merge_strata(counts, self.within)
        versus = [name for name in groups.targets if name != self.target] if self.versus is None else list(self.versus)
        counted = list(groups.actors if self.actors_counted is None else self.actors_counted)
        if self.target in versus:
            raise ValueError("target cannot also be in versus")
        if self.actor not in counted:
            raise ValueError("actor must be in actors_counted")
        others = [name for name in counted if name != self.actor]
        if not others or not versus:
            raise ValueError("nothing to compare with")
        cells = [count_events(counts, groups, actors, targets) for targets in ([self.target], versus) for actors in ([self.actor], others)]
        return np.stack(cells, -1).reshape(-1, 2, 2)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the Mantel-Haenszel ratio of *expected* counts.

        It equals the common odds ratio when strata agree. When they differ it is a weighted summary, and
        the weights depend on which counts are passed in.
        """
        return mantel_haenszel_ratio(self.tables(expected, groups))
