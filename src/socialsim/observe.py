"""How true events become records.

A pipeline is an ordered list of stages. Composed, it is one array,

    kernel[k, i, j, a, b] = P(recorded as actor a and target b | true actor i, true target j, stratum k)

whose last index on ``a`` and ``b`` means "label missing". A true pair's entries may sum to less than
one: the shortfall is the chance that the event never becomes a record. Every engine uses the same
kernel, so an observation model cannot behave differently between them. The first axis has length 1 when
the same probabilities apply everywhere.

Every probability may depend on *both* true groups. A single error rate cannot represent a label that is
wrong more often for some pairs than for others. A leading axis with one entry per stratum makes a
probability vary between strata too.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from socialsim.arrays import Array, Settings


class Stage(Protocol):
    """One step between an event and its record."""

    def apply(self, kernel: Array) -> Array:
        """Return the kernel after this step."""
        ...


def _probabilities(values: ArrayLike, name: str, shape: tuple[int, ...]) -> Array:
    """Return [K, *shape], where K is 1 or the number of strata."""
    array = np.asarray(values, float)
    if not np.all((array >= 0) & (array <= 1)):
        raise ValueError(f"{name} must lie in [0, 1]")
    strata = array.shape[0] if array.ndim > len(shape) else 1
    try:
        return np.broadcast_to(array, (strata, *shape))
    except ValueError as err:
        raise ValueError(f"{name} has shape {array.shape}, which does not fit {shape} or one of those per stratum") from err


def _confusion(values: ArrayLike, other: int, size: int) -> Array:
    """Return [K, other party's group, label, recorded label], where a missing label stays missing."""
    table = _probabilities(values, "confusion", (other, size, size))
    if not np.allclose(table.sum(-1), 1):
        raise ValueError("each confusion row must sum to 1")
    padded = np.zeros((table.shape[0], other, size + 1, size + 1))
    padded[..., :size, :size] = table
    padded[..., size, size] = 1
    return padded


@dataclass(frozen=True)
class Reporting(Settings):
    """Chance that an event is recorded at all: a scalar, [actor, target], or one of those per stratum."""

    prob: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Thin each true pair."""
        return kernel * _probabilities(self.prob, "prob", kernel.shape[1:3])[..., None, None]


@dataclass(frozen=True)
class ActorLabelError(Settings):
    """Actor misclassification: [label, recorded], [true target, label, recorded], or the latter per stratum."""

    confusion: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Relabel actors."""
        actors, targets = kernel.shape[1:3]
        relabeled: Array = np.einsum("...ijab,...jac->...ijcb", kernel, _confusion(self.confusion, targets, actors))
        return relabeled


@dataclass(frozen=True)
class TargetLabelError(Settings):
    """Target misclassification: [label, recorded], [true actor, label, recorded], or the latter per stratum."""

    confusion: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Relabel targets."""
        actors, targets = kernel.shape[1:3]
        relabeled: Array = np.einsum("...ijab,...ibc->...ijac", kernel, _confusion(self.confusion, actors, targets))
        return relabeled


@dataclass(frozen=True)
class MissingLabel(Settings):
    """Chance that each label is left blank: scalars, [true actor, true target], or the latter per stratum."""

    actor: ArrayLike = 0.0
    target: ArrayLike = 0.0

    def apply(self, kernel: Array) -> Array:
        """Move probability from known labels to the missing index."""
        actor = _probabilities(self.actor, "actor", kernel.shape[1:3])[..., None]
        target = _probabilities(self.target, "target", kernel.shape[1:3])[..., None]
        strata = max(kernel.shape[0], actor.shape[0], target.shape[0])
        result = np.broadcast_to(kernel, (strata, *kernel.shape[1:])).copy()
        result[..., -1, :] += actor * result[..., :-1, :].sum(-2)
        result[..., :-1, :] *= 1 - actor[..., None]
        result[..., -1] += target * result[..., :-1].sum(-1)
        result[..., :-1] *= 1 - target[..., None]
        return result


@dataclass(frozen=True)
class Pipeline(Settings):
    """Observation stages, applied in order. No stages means perfect observation."""

    stages: tuple[Stage, ...] = ()

    def kernel(self, n_actors: int, n_targets: int) -> Array:
        """Compose the stages, [K, I, J, I+1, J+1]. K is 1 unless a stage varies by stratum."""
        kernel = np.zeros((1, n_actors, n_targets, n_actors + 1, n_targets + 1))
        actor, target = np.indices((n_actors, n_targets))
        kernel[:, actor, target, actor, target] = 1
        for stage in self.stages:
            kernel = stage.apply(kernel)
        return kernel

    def expected(self, truth: Array) -> Array:
        """Return expected records [S, I+1, J+1] for expected true events [S, I, J]."""
        kernel = self.kernel(*truth.shape[1:])
        check_strata(kernel, len(truth))
        recorded: Array = np.einsum("sij,sijab->sab", truth, kernel) if len(kernel) > 1 else np.einsum("sij,ijab->sab", truth, kernel[0])
        return recorded


def check_strata(kernel: Array, n_strata: int) -> None:
    """Raise unless the kernel has one entry for all strata or one for each."""
    if len(kernel) not in (1, n_strata):
        raise ValueError(f"an observation stage has probabilities for {len(kernel)} strata, but the world has {n_strata}")


def complete_cases(recorded: Array) -> Array:
    """Drop records with either label missing."""
    return recorded[:, :-1, :-1]
