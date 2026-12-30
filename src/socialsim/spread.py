"""How much a disease spreads and how unevenly, from traced infections or from cluster sizes."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import polygamma, psi

from socialsim.arrays import Array
from socialsim.estimate import Scale
from socialsim.fraction import Measurement
from socialsim.outbreak import CLUSTER_SIZES, INFECTIONS
from socialsim.world import Groups

# Dispersions outside this range are called infinite or zero.
DISPERSIONS = (1e-6, 1e6)


class NegativeBinomial(NamedTuple):
    """A fitted distribution of infections per case, with standard errors on the log scale."""

    mean: float
    dispersion: float
    mean_se: float
    dispersion_se: float


def _histogram(counts: Array, groups: Groups, kind: str, cell: str) -> Array:
    if groups.actors != (kind,):
        raise TypeError(f"this question needs {kind}, from {cell}")
    return counts


def fit_negative_binomial(cases: Array) -> NegativeBinomial:
    """Fit by maximum likelihood to the number of cases with 0, 1, 2, ... infections.

    The dispersion is infinite when counts vary no more than chance would make them, and has no error then.
    """
    number = np.arange(len(cases))
    total = cases.sum()
    mean = float(cases @ number / total) if total > 0 else np.nan
    if not mean > 0:
        return NegativeBinomial(mean, np.nan, np.nan, np.nan)

    def score(log_dispersion: float) -> float:
        size = np.exp(log_dispersion)
        return float(cases @ (psi(number + size) - psi(size)) - total * np.log1p(mean / size))

    low, high = np.log(DISPERSIONS)
    if cases @ (number - mean) ** 2 <= total * mean or score(high) >= 0:
        return NegativeBinomial(mean, np.inf, float((total * mean) ** -0.5), np.nan)
    size = float(np.exp(brentq(score, low, high, xtol=1e-13)))
    information = -(cases @ (polygamma(1, number + size) - polygamma(1, size))) - total * (1 / size - 1 / (size + mean))
    return NegativeBinomial(mean, size, float(((1 / mean + 1 / size) / total) ** 0.5), float(1 / (size * information**0.5)))


def top_share(cases: Array, of: float) -> float:
    """Return the smallest share of cases that together caused the share ``of`` of infections.

    It counts infections that happened. A share of *expected* infections would be larger, because chance alone
    makes some cases infect nobody.
    """
    number = np.arange(len(cases))[::-1]
    infections = np.r_[0, np.cumsum(cases[::-1] * number)]
    if not infections[-1] > 0:
        return np.nan
    people = np.r_[0, np.cumsum(cases[::-1])]
    used = np.r_[True, np.diff(infections) > 0]
    return float(np.interp(of, infections[used] / infections[-1], people[used] / people[-1]))


def _fitted_top_share(mean: float, dispersion: float, of: float) -> float:
    chance = dispersion / (dispersion + mean)
    number = np.arange(int(stats.nbinom.isf(1e-12, dispersion, chance)) + 2)
    return top_share(stats.nbinom.pmf(number, dispersion, chance), of)


def mean_infections(cases: Array) -> Measurement:
    """Estimate infections per case. The p-value tests a mean of 1, where an outbreak neither grows nor shrinks."""
    fit = fit_negative_binomial(cases)
    if not np.isfinite(fit.mean_se):
        return Measurement(np.nan, np.nan, np.nan, Scale.LOG)
    point = float(np.log(fit.mean))
    return Measurement(point, fit.mean_se, float(2 * stats.norm.sf(abs(point / fit.mean_se))), Scale.LOG)


def dispersion(cases: Array) -> Measurement:
    """Estimate the dispersion. There is no estimate when counts vary no more than chance."""
    fit = fit_negative_binomial(cases)
    if not np.isfinite(fit.dispersion_se):
        return Measurement(np.nan, np.nan, np.nan, Scale.LOG)
    return Measurement(float(np.log(fit.dispersion)), fit.dispersion_se, np.nan, Scale.LOG)


def cluster_mean_infections(clusters: Array) -> Measurement:
    """Estimate infections per case from the number of clusters of each size, as 1 - 1 / (mean size).

    It assumes that every cluster is one whole chain.
    """
    size, total = np.arange(len(clusters)), clusters.sum()
    mean = float(clusters @ size / total) if total > 1 else np.nan
    if not mean > 1:
        return Measurement(np.nan, np.nan, np.nan, Scale.LOG)
    spread = float((clusters @ (size - mean) ** 2 / (total - 1) / total) ** 0.5)
    infections = 1 - 1 / mean
    return Measurement(float(np.log(infections)), spread / mean**2 / infections, np.nan, Scale.LOG)


@dataclass(frozen=True)
class Reproduction:
    """The mean number of people that a case infects, from an ``OutbreakCell``."""

    @property
    def measure(self) -> str:
        """What the number is."""
        return "mean infections"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Array], Measurement]:
        """The estimator to use unless another is named."""
        return mean_infections

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return the number of cases with each number of infections."""
        return _histogram(counts, groups, INFECTIONS, "an OutbreakCell")

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the mean of *expected* counts."""
        cases = self.tables(expected, groups)
        return float(cases @ np.arange(len(cases)) / cases.sum())


@dataclass(frozen=True)
class Dispersion:
    """How unevenly cases infect others: the dispersion of the negative binomial closest to the counts.

    Small values mean superspreading. It is infinite when counts vary no more than chance.
    """

    @property
    def measure(self) -> str:
        """What the number is."""
        return "dispersion"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Array], Measurement]:
        """The estimator to use unless another is named."""
        return dispersion

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return the number of cases with each number of infections."""
        return _histogram(counts, groups, INFECTIONS, "an OutbreakCell")

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the dispersion fitted to *expected* counts."""
        return fit_negative_binomial(self.tables(expected, groups)).dispersion


@dataclass(frozen=True)
class TopShare:
    """The smallest share of cases behind the share ``of`` of infections, as in "20% of cases cause 80%".

    The value comes from the counts themselves. The estimator reads it off a fitted negative binomial, as
    published studies do, so it is a little off when infections per case follow something else.
    """

    of: float = 0.8

    def __post_init__(self) -> None:
        """Refuse a share that is not between 0 and 1."""
        if not 0 < self.of < 1:
            raise ValueError("of must be between 0 and 1")

    @property
    def measure(self) -> str:
        """What the number is."""
        return "share of cases"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOGIT

    @property
    def estimator(self) -> Callable[[tuple[Array, float]], Measurement]:
        """The estimator to use unless another is named."""
        return fitted_top_share

    def tables(self, counts: Array, groups: Groups) -> tuple[Array, float]:
        """Return the number of cases with each number of infections, and the share asked about."""
        return _histogram(counts, groups, INFECTIONS, "an OutbreakCell"), self.of

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the share of cases in *expected* counts."""
        return top_share(*self.tables(expected, groups))


def fitted_top_share(asked: tuple[Array, float]) -> Measurement:
    """Estimate the share of cases behind a share of infections, from a fitted negative binomial."""
    cases, of = asked
    fit = fit_negative_binomial(cases)
    if not np.isfinite(fit.dispersion_se):
        return Measurement(np.nan, np.nan, np.nan, Scale.LOGIT)
    step = 1e-3

    def shifted(mean: float, uneven: float) -> float:
        return Scale.LOGIT.apply(_fitted_top_share(fit.mean * np.exp(mean), fit.dispersion * np.exp(uneven), of))

    slopes = np.array([shifted(step, 0) - shifted(-step, 0), shifted(0, step) - shifted(0, -step)]) / (2 * step)
    # The mean and the dispersion are estimated independently in large samples.
    error = float(np.hypot(*(slopes * [fit.mean_se, fit.dispersion_se])))
    return Measurement(shifted(0, 0), error, np.nan, Scale.LOGIT)


@dataclass(frozen=True)
class ClusterReproduction:
    """The mean number of people that a case infects, worked out from cluster sizes in a ``ChainCell``."""

    @property
    def measure(self) -> str:
        """What the number is."""
        return "mean infections"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Array], Measurement]:
        """The estimator to use unless another is named."""
        return cluster_mean_infections

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return the number of clusters of each size."""
        return _histogram(counts, groups, CLUSTER_SIZES, "a ChainCell")

    def value(self, expected: Array, groups: Groups) -> float:
        """Return 1 - 1 / (mean size) for *expected* counts."""
        clusters = self.tables(expected, groups)
        return float(1 - clusters.sum() / (clusters @ np.arange(len(clusters))))
