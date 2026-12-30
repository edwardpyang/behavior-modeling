"""How true events become records.

A pipeline is an ordered list of stages. Composed, it is one array,

    kernel[i, j, a, b] = P(recorded as actor a and target b | true actor i, true target j)

whose last index on ``a`` and ``b`` means "label missing". A true pair's entries may sum to less than
one: the shortfall is the chance that the event never becomes a record. Every engine uses the same
kernel, so an observation model cannot behave differently between them.

Every probability may depend on *both* true groups. A single error rate cannot represent a label that is
wrong more often for some pairs than for others.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from socialsim.arrays import Array


class Stage(Protocol):
    """One step between an event and its record."""

    def apply(self, kernel: Array) -> Array:
        """Return the kernel after this step."""
        ...


def _probabilities(values: ArrayLike, name: str, shape: tuple[int, ...]) -> Array:
    array = np.asarray(values, float)
    if not np.all((array >= 0) & (array <= 1)):
        raise ValueError(f"{name} must lie in [0, 1]")
    try:
        return np.broadcast_to(array, shape)
    except ValueError as err:
        raise ValueError(f"{name} has shape {array.shape}, which does not fit {shape}") from err


def _confusion(values: ArrayLike, other: int, size: int) -> Array:
    """Return [other party's group, label, recorded label], where a missing label stays missing."""
    table = _probabilities(values, "confusion", (other, size, size))
    if not np.allclose(table.sum(-1), 1):
        raise ValueError("each confusion row must sum to 1")
    padded = np.zeros((other, size + 1, size + 1))
    padded[:, :size, :size] = table
    padded[:, size, size] = 1
    return padded


@dataclass(frozen=True)
class Reporting:
    """Chance that an event is recorded at all: a scalar, or [actor, target]."""

    prob: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Thin each true pair."""
        return kernel * _probabilities(self.prob, "prob", kernel.shape[:2])[:, :, None, None]


@dataclass(frozen=True)
class ActorLabelError:
    """Actor misclassification: [label, recorded], or [true target, label, recorded]."""

    confusion: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Relabel actors."""
        actors, targets = kernel.shape[:2]
        relabeled: Array = np.einsum("ijab,jac->ijcb", kernel, _confusion(self.confusion, targets, actors))
        return relabeled


@dataclass(frozen=True)
class TargetLabelError:
    """Target misclassification: [label, recorded], or [true actor, label, recorded]."""

    confusion: ArrayLike

    def apply(self, kernel: Array) -> Array:
        """Relabel targets."""
        actors, targets = kernel.shape[:2]
        relabeled: Array = np.einsum("ijab,ibc->ijac", kernel, _confusion(self.confusion, actors, targets))
        return relabeled


@dataclass(frozen=True)
class MissingLabel:
    """Chance that each label is left blank: scalars, or [true actor, true target]."""

    actor: ArrayLike = 0.0
    target: ArrayLike = 0.0

    def apply(self, kernel: Array) -> Array:
        """Move probability from known labels to the missing index."""
        actor = _probabilities(self.actor, "actor", kernel.shape[:2])[:, :, None]
        target = _probabilities(self.target, "target", kernel.shape[:2])[:, :, None]
        result = kernel.copy()
        result[:, :, -1, :] += actor * result[:, :, :-1, :].sum(2)
        result[:, :, :-1, :] *= 1 - actor[..., None]
        result[:, :, :, -1] += target * result[:, :, :, :-1].sum(3)
        result[:, :, :, :-1] *= 1 - target[..., None]
        return result


@dataclass(frozen=True)
class Pipeline:
    """Observation stages, applied in order. No stages means perfect observation."""

    stages: tuple[Stage, ...] = ()

    def kernel(self, n_actors: int, n_targets: int) -> Array:
        """Compose the stages, [I, J, I+1, J+1]."""
        kernel = np.zeros((n_actors, n_targets, n_actors + 1, n_targets + 1))
        actor, target = np.indices((n_actors, n_targets))
        kernel[actor, target, actor, target] = 1
        for stage in self.stages:
            kernel = stage.apply(kernel)
        return kernel

    def expected(self, truth: Array) -> Array:
        """Return expected records [S, I+1, J+1] for expected true events [S, I, J]."""
        recorded: Array = np.einsum("sij,ijab->sab", truth, self.kernel(*truth.shape[1:]))
        return recorded


def complete_cases(recorded: Array) -> Array:
    """Drop records with either label missing."""
    return recorded[:, :-1, :-1]
