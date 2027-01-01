"""Shares and rates: events counted against something, rather than against each other."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import stats

from socialsim.arrays import Array, Settings
from socialsim.estimand import count_events
from socialsim.estimate import Scale
from socialsim.world import Groups


class Fractions(NamedTuple):
    """Events and what they are counted against, [S, 1] or [S, 2]: the target, then ``versus`` if there is one.

    ``weights`` has one entry per stratum and sums to 1. ``part`` says that the events are among those they
    are counted against, as in a share. In a rate they are not.
    """

    events: Array
    out_of: Array
    weights: Array
    part: bool


class Measurement(NamedTuple):
    """A share, a rate, or the ratio of two, on the scale where its error is closest to normal.

    ``p`` is a two-sided test that the ratio is 1. It is NaN for a single share or rate, which has nothing to
    be compared with.
    """

    point: float
    se: float
    p: float
    scale: Scale

    @property
    def value(self) -> float:
        """The estimate as a share, rate or ratio."""
        return self.scale.undo(self.point)

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Return a Wald interval for ``value``."""
        half = float(stats.norm.ppf(0.5 + level / 2)) * self.se
        return self.scale.undo(self.point - half), self.scale.undo(self.point + half)


def _values(fractions: Fractions) -> Array:
    """Return the weighted average for each side. NaN if a stratum that counts has nothing to divide by."""
    used = fractions.weights > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        values: Array = fractions.weights[used] @ (fractions.events[used] / fractions.out_of[used])
    return values


def _value(fractions: Fractions) -> float:
    values = _values(fractions)
    if len(values) == 1:
        return float(values[0])
    return float(values[0] / values[1]) if values[1] > 0 else np.nan


def standardized(fractions: Fractions) -> Measurement:
    """Estimate a weighted average of stratum shares or rates, or the ratio of two, with a Wald p-value.

    The error is binomial for a share and Poisson for a rate, and assumes that events are independent. It is
    too small when many strata have no events, because they add nothing to it.
    """
    if not isinstance(fractions, Fractions):
        raise TypeError("standardized needs a Share or a Rate; use mantel_haenszel or conditional_logit for an OddsRatio")
    single = fractions.events.shape[1] == 1
    scale = Scale.LOGIT if single and fractions.part else Scale.LOG
    values = _values(fractions)
    undefined = Measurement(np.nan, np.nan, np.nan, scale)
    if not np.all(np.isfinite(values)) or np.any(values <= 0) or (fractions.part and np.any(values >= 1)):
        return undefined  # The point is infinite on this scale, or there is nothing to divide by.
    used = fractions.weights > 0
    weights, out_of = fractions.weights[used], fractions.out_of[used]
    rates = fractions.events[used] / out_of
    variance = weights**2 @ (rates * (1 - rates if fractions.part else 1) / out_of)
    if np.any(variance <= 0):
        return undefined  # Every stratum's share is 0 or 1. That is too little data, not certainty.
    if single:
        slope = 1 / (values[0] * (1 - values[0] if fractions.part else 1))
        return Measurement(scale.apply(values[0]), float(slope * variance[0] ** 0.5), np.nan, scale)
    point, error = scale.apply(values[0] / values[1]), float((variance / values**2).sum() ** 0.5)
    return Measurement(point, error, float(2 * stats.norm.sf(abs(point / error))), scale)


def _fractions(events: Array, out_of: Array, standard: Array | None, *, part: bool) -> Fractions:
    """Pool all strata, or weight each of them by ``standard``."""
    if standard is None:
        return Fractions(events.sum(0, keepdims=True), out_of.sum(0, keepdims=True), np.ones(1), part)
    weights = np.asarray(standard, float)
    if weights.shape != events.shape[:1]:
        raise ValueError(f"standard needs one weight per stratum: got {weights.shape} for {events.shape[0]} strata")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("standard must be finite and non-negative, with a positive total")
    return Fractions(events, out_of, weights / weights.sum(), part)


def _sides(target: str, versus: tuple[str, ...] | None) -> list[list[str]]:
    if versus is None:
        return [[target]]
    if target in versus or not versus:
        raise ValueError("versus must name other target groups")
    return [[target], list(versus)]


@dataclass(frozen=True)
class Share(Settings):
    """Share of ``target``'s events whose actor is ``actor``, or its ratio to the share among ``versus``.

    ``versus``: target groups to divide by, taken together. Default: none, so the share itself.
    ``actors_counted``: actor groups in the whole that the share is part of. Default: all.
    ``standard``: one weight per stratum. The result is then what the share would be if events were spread over
    strata in that way. Default: pool the strata, so a different mix of strata changes the share.

    Loss that depends on the actor alone does not cancel here. It does cancel from an odds ratio that pools no
    actor groups with different losses. Loss that depends on the target alone cancels here, unless ``versus``
    pools target groups with different losses, or strata with different losses are pooled for lack of ``standard``.
    """

    actor: str
    target: str
    versus: tuple[str, ...] | None = None
    actors_counted: tuple[str, ...] | None = None
    standard: Array | None = field(default=None, compare=False)

    @property
    def measure(self) -> str:
        """What the number is."""
        return "share" if self.versus is None else "share ratio"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOGIT if self.versus is None else Scale.LOG

    @property
    def estimator(self) -> Callable[[Fractions], Measurement]:
        """The estimator to use unless another is named."""
        return standardized

    def tables(self, counts: Array, groups: Groups) -> Fractions:
        """Return the events with this actor and all counted events, by stratum."""
        counted = list(groups.actors if self.actors_counted is None else self.actors_counted)
        if self.actor not in counted:
            raise ValueError("actor must be in actors_counted")
        sides = _sides(self.target, self.versus)
        events, out_of = (np.stack([count_events(counts, groups, actors, side) for side in sides], 1) for actors in ([self.actor], counted))
        return _fractions(events, out_of, self.standard, part=True)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the share, or ratio of shares, in *expected* counts."""
        return _value(self.tables(expected, groups))


@dataclass(frozen=True)
class Rate(Settings):
    """Events for ``target`` per member of a known population, or its ratio to the rate among ``versus``.

    ``population``: what to divide by for each target group, such as people, trips or years. Give [S, J] by
    stratum, or [J] for the total over all strata. ``standard`` needs it by stratum. It is taken as right.
    When it comes from the same faulty records as the events, use ``Share``.
    ``actor``: count only events with this actor. Default: all events.
    ``versus``: target groups to divide by, taken together. Default: none, so the rate itself.
    ``standard``: one weight per stratum, as in an age-adjusted rate. Default: pool the strata.
    ``per``: report the rate per this many.
    """

    target: str
    population: Array = field(compare=False)
    actor: str | None = None
    versus: tuple[str, ...] | None = None
    standard: Array | None = field(default=None, compare=False)
    per: float = 1

    @property
    def measure(self) -> str:
        """What the number is."""
        return "rate" if self.versus is None else "rate ratio"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Fractions], Measurement]:
        """The estimator to use unless another is named."""
        return standardized

    def tables(self, counts: Array, groups: Groups) -> Fractions:
        """Return events and population by stratum."""
        population = np.asarray(self.population, float)
        shape = counts.shape[0], len(groups.targets)
        if population.shape not in (shape, shape[1:]):
            raise ValueError(f"population must have shape {shape[1:]} or {shape}: got {population.shape}")
        if not np.all(np.isfinite(population)) or np.any(population < 0):
            raise ValueError("population must be finite and non-negative")
        if population.ndim == 1:
            if self.standard is not None:
                raise ValueError("standard needs the population of each stratum, [S, J]")
            population = np.broadcast_to(population / len(counts), shape)
        actors = list(groups.actors) if self.actor is None else [self.actor]
        sides = _sides(self.target, self.versus)
        events = np.stack([count_events(counts, groups, actors, side) for side in sides], 1)
        members = population / self.per
        out_of = np.stack([members[:, [groups.targets.index(name) for name in side]].sum(1) for side in sides], 1)
        return _fractions(events, out_of, self.standard, part=False)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the rate, or ratio of rates, in *expected* counts."""
        return _value(self.tables(expected, groups))
