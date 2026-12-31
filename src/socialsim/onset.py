"""How much infection happens before symptoms, and how long symptoms take, from pairs with uncertain dates."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, Protocol

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammainc

from socialsim.arrays import Array
from socialsim.estimate import Scale
from socialsim.fraction import Measurement
from socialsim.timing import PAIR_DAYS, PairRecords, day_chances
from socialsim.world import Groups

TINY = 1e-300
STEP = 1e-3  # For numerical derivatives.
UNFITTED = 1e10
PROFILE_STEPS, PROFILE_TOLERANCE = 5_000, 1e-9
# Fits that end outside these limits have not found a curve: the likelihood keeps rising toward an edge.
SPREADS, SHAPES = (0.05, 100.0), (0.05, 2_000.0)


class PairQuestion(Protocol):
    """A question about pairs, which an estimator can answer from a fitted curve or from one day for each infection."""

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        ...

    def from_times(self, times: Array, curve: Any) -> float:
        """Answer from [mean, log sd, log mean incubation period, log shape], on the question's scale."""
        ...

    def from_days(self, infected: Array, onset: Array, count: Array) -> Measurement:
        """Answer from days that are taken as known."""
        ...


class AskedOfPairs(NamedTuple):
    """Records, and what is asked of them. Every estimator for pairs takes this."""

    records: PairRecords
    question: PairQuestion


class FittedTimes(NamedTuple):
    """Curves fitted to pairs.

    ``mean`` and ``sd`` are the location and scale of the curve for the time of infection, which are the mean and
    standard deviation of a normal curve only. ``covariance`` is for [mean, log sd, log mean incubation period, log
    shape], and is NaN if the data do not determine all four.
    """

    mean: float
    sd: float
    incubation_mean: float
    incubation_shape: float
    share_before: float
    log_likelihood: float
    covariance: Array


class FreeProfile(NamedTuple):
    """The most likely share of infections on each day, with no curve assumed for them."""

    days: Array
    share: Array
    incubation_mean: float
    incubation_shape: float
    log_likelihood: float

    def between(self, first: int, last: int) -> float:
        """Return the share of infections from day ``first`` to day ``last``."""
        return float(self.share[(self.days >= first) & (self.days <= last)].sum())


def _incubation(mean: float, shape: float) -> Callable[[Array], Array]:
    def passed(time: Array) -> Array:
        # The gamma distribution, without the checks that make SciPy's own slow to call many times.
        chance: Array = gammainc(shape, np.maximum(time, 0) * shape / mean)
        return chance

    return passed


class _Windows:
    """The days on which each record allows infection, ready to add up chances over."""

    def __init__(self, records: PairRecords) -> None:
        used = records.count > 0
        self.first, self.last, self.onset = records.first[used], records.last[used], records.onset[used]
        self.count = records.count[used]
        self.days: Array = np.arange(self.first.min(), self.last.max() + 1)
        self.lags = int((self.onset - self.first).max()) + 1

    def add_up(self, chance: Array) -> Array:
        """Add chances by day and lag, [D, lags], over the days in each window. The onset stays fixed."""
        days = len(self.days)
        by_onset = np.zeros((days + 1, days + self.lags))
        place = np.arange(days)[:, None] + np.arange(self.lags)
        by_onset[np.arange(1, days + 1)[:, None], place] = chance
        total = by_onset.cumsum(0)
        start, onset = self.days[0], self.onset - self.days[0]
        found: Array = total[self.last - start + 1, onset] - total[self.first - start, onset]
        return found


def fit_times(records: PairRecords, curve: Any = stats.norm) -> FittedTimes:
    """Fit a curve to the time of infection and a gamma distribution to the incubation period, by maximum likelihood.

    Each record counts every day in its window, weighed by how likely the curves make it. ``curve`` is any
    distribution in SciPy that has only a location and a scale. This assumes that pairs are independent, that no pairs
    are missing because of their dates, and that the dates are right apart from the windows.

    Everything is NaN if there is no best curve. That happens when infection could always have come at the same time,
    as in very few pairs or in pairs from one event, because the fitted spread then shrinks to nothing.
    """
    unfitted = FittedTimes(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.full((4, 4), np.nan))
    if records.count.sum() <= 0:
        return unfitted
    windows = _Windows(records)
    total = float(windows.count.sum())

    def loss(times: Array) -> float:
        if np.abs(times).max() > 50:
            return UNFITTED
        spread, mean, shape = np.exp(times[1:])

        def before(time: Array) -> Array:
            chance: Array = curve.cdf(time, times[0], spread)
            return chance

        chance = windows.add_up(day_chances(before, _incubation(mean, shape), windows.days, windows.lags))
        likelihood = float(windows.count @ np.log(np.maximum(chance, TINY)))
        return -likelihood / total

    middle = (windows.first + windows.last) / 2
    lag = max(float(windows.count @ (windows.onset - middle) / total), 0.5)
    center = float(windows.count @ middle / total)
    width = max(float(windows.count @ (middle - center) ** 2 / total) ** 0.5, 0.5)
    fit = minimize(loss, [center, np.log(width), np.log(lag), 1.0], method="BFGS", options={"gtol": 1e-5})
    if not np.isfinite(fit.fun) or fit.fun >= UNFITTED or np.abs(fit.jac).max() > 1e-3:
        return unfitted
    spread, mean, shape = np.exp(fit.x[1:]).tolist()
    if not (SPREADS[0] < spread < SPREADS[1] and SHAPES[0] < shape < SHAPES[1]):
        return unfitted
    covariance = _inverse(_curvature(loss, fit.x) * total)
    return FittedTimes(float(fit.x[0]), spread, mean, shape, float(curve.cdf(0, fit.x[0], spread)), -fit.fun * total, covariance)


def _curvature(loss: Callable[[Array], float], at: Array) -> Array:
    """Return second derivatives by central differences."""
    size, step = len(at), 0.01
    moves = np.eye(size) * step
    result = np.empty((size, size))
    for row in range(size):
        for column in range(row + 1):
            corners = [sign * other * loss(at + sign * moves[row] + other * moves[column]) for sign in (1, -1) for other in (1, -1)]
            result[row, column] = result[column, row] = sum(corners) / (4 * step**2)
    return result


def _inverse(information: Array) -> Array:
    values, vectors = np.linalg.eigh(information)
    if values[0] <= 1e-9 * values[-1]:
        return np.full_like(information, np.nan)
    inverse: Array = (vectors / values) @ vectors.T
    return inverse


def joint_fit(asked: AskedOfPairs) -> Measurement:
    """Answer from both curves, fitted together over every day in each window. See ``fit_times``."""
    fit = fit_times(asked.records)
    times = np.array([fit.mean, *np.log([fit.sd, fit.incubation_mean, fit.incubation_shape])])

    def answer(at: Array) -> float:
        return asked.question.from_times(at, stats.norm)

    slopes = np.array([answer(times + move) - answer(times - move) for move in np.eye(4) * STEP]) / (2 * STEP)
    return Measurement(answer(times), float((slopes @ fit.covariance @ slopes) ** 0.5), np.nan, asked.question.scale)


def window_start(asked: AskedOfPairs) -> Measurement:
    """Answer as if every infection happened on the first day of its window."""
    records = asked.records
    return asked.question.from_days(records.first, records.onset, records.count)


def window_middle(asked: AskedOfPairs) -> Measurement:
    """Answer as if every infection happened in the middle of its window."""
    records = asked.records
    return asked.question.from_days((records.first + records.last) / 2, records.onset, records.count)


def window_end(asked: AskedOfPairs) -> Measurement:
    """Answer as if every infection happened on the last day of its window."""
    records = asked.records
    return asked.question.from_days(records.last, records.onset, records.count)


def share_bounds(records: PairRecords) -> tuple[float, float]:
    """Return the lowest and highest share of these infections that can have come before symptoms.

    Nothing is assumed except that the dates are right. An infection on the day of symptoms can be either.
    """
    total = records.count.sum()
    return float(records.count[records.last < 0].sum() / total), float(records.count[records.first <= 0].sum() / total)


def free_profile(records: PairRecords) -> FreeProfile:
    """Fit any share of infections on each day, with a gamma incubation period, by maximum likelihood.

    It is a diagnostic. It shows spikes that a smooth curve hides, and it is far too jagged to be an estimate of
    how infection varies from day to day. Within a day, infection is equally likely at any time.
    """
    windows = _Windows(records)
    allowed = (windows.days >= windows.first[:, None]) & (windows.days <= windows.last[:, None])
    lag = np.clip(windows.onset[:, None] - windows.days, 0, windows.lags - 1)
    total = windows.count.sum()

    def fit(incubation: Array, share: Array) -> tuple[Array, float]:
        passed = day_chances(lambda time: time, _incubation(*np.exp(incubation).tolist()), np.zeros(1), windows.lags)[0]
        chance = np.where(allowed, passed[lag], 0)
        for _ in range(PROFILE_STEPS):
            gain = (windows.count / np.maximum(chance @ share, TINY)) @ chance / total
            share = share * gain
            if gain.max() < 1 + PROFILE_TOLERANCE:  # No day could take a larger share and raise the likelihood.
                break
        return share, float(windows.count @ np.log(np.maximum(chance @ share, TINY)))

    even: Array = np.full(len(windows.days), 1 / len(windows.days))
    mean = max(float(windows.count @ (windows.onset - (windows.first + windows.last) / 2) / total), 0.5)
    options = {"xatol": 1e-3, "fatol": 1e-4}
    best = minimize(lambda at: -fit(at, even)[1], [np.log(mean), 1.0], method="Nelder-Mead", options=options)
    share, likelihood = fit(best.x, even)
    mean, shape = np.exp(best.x).tolist()
    return FreeProfile(windows.days, share, mean, shape, likelihood)


def _records(counts: Array, groups: Groups) -> PairRecords:
    if groups.actors != (PAIR_DAYS,):
        raise TypeError(f"this question needs {PAIR_DAYS}, from a PairCell")
    first, more, onset = np.nonzero(counts)
    zero = groups.targets.index("0")
    return PairRecords(first - zero, first - zero + more, onset - zero, counts[first, more, onset])


def _true_pairs(expected: Array, groups: Groups) -> Array:
    if groups.actors != (PAIR_DAYS,):
        raise TypeError(f"this question needs {PAIR_DAYS}, from a PairCell")
    if expected.shape[0] != 2:
        raise TypeError("records of dates hold no answer until a method interprets them; use Analysis(question, method).recorded(...)")
    return expected


@dataclass(frozen=True)
class ShareBefore:
    """The share of infections that happen before the infector's symptoms begin.

    The truth divides the day of symptoms at the moment they begin. ``joint_fit`` does too. Estimators that give
    each infection one day count only earlier days, as studies do, so they miss the first part of that day.
    """

    needs_method: ClassVar[bool] = True

    @property
    def measure(self) -> str:
        """What the number is."""
        return "share before"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOGIT

    @property
    def estimator(self) -> Callable[[AskedOfPairs], Measurement]:
        """The estimator to use unless another is named."""
        return joint_fit

    def tables(self, counts: Array, groups: Groups) -> AskedOfPairs:
        """Return the distinct records, and this question."""
        return AskedOfPairs(_records(counts, groups), self)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the share in expected true pairs."""
        pairs = _true_pairs(expected, groups)
        return float(pairs[0].sum() / pairs.sum())

    def from_times(self, times: Array, curve: Any) -> float:
        """Read the share off the curve for the time of infection."""
        at = -times[0] / np.exp(times[1])
        return float(curve.logcdf(at) - curve.logsf(at))

    def from_days(self, infected: Array, onset: Array, count: Array) -> Measurement:
        """Count the infections on earlier days."""
        total = count.sum()
        share = float(count[infected < 0].sum() / total) if total > 0 else np.nan
        if not 0 < share < 1:
            return Measurement(np.nan, np.nan, np.nan, self.scale)
        return Measurement(self.scale.apply(share), float((share * (1 - share) * total) ** -0.5), np.nan, self.scale)


@dataclass(frozen=True)
class MeanIncubation:
    """The mean number of days from infection to symptoms, in the people infected."""

    needs_method: ClassVar[bool] = True

    @property
    def measure(self) -> str:
        """What the number is."""
        return "incubation days"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[AskedOfPairs], Measurement]:
        """The estimator to use unless another is named."""
        return joint_fit

    def tables(self, counts: Array, groups: Groups) -> AskedOfPairs:
        """Return the distinct records, and this question."""
        return AskedOfPairs(_records(counts, groups), self)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the mean in expected true pairs."""
        pairs = _true_pairs(expected, groups)
        # Whole days between two moments are right on average, whatever the time of day.
        return float(pairs.sum((0, 1)) @ np.arange(pairs.shape[2]) / pairs.sum())

    def from_times(self, times: Array, curve: Any) -> float:
        """Read the mean off the fit."""
        return float(times[2])

    def from_days(self, infected: Array, onset: Array, count: Array) -> Measurement:
        """Average the days from infection to symptoms."""
        total, days = count.sum(), onset - infected
        mean = float(count @ days / total) if total > 1 else np.nan
        if not mean > 0:
            return Measurement(np.nan, np.nan, np.nan, self.scale)
        error = float((count @ (days - mean) ** 2 / (total - 1) / total) ** 0.5) / mean
        return Measurement(float(np.log(mean)), error or np.nan, np.nan, self.scale)
