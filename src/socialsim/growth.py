"""How fast cases grow and how many people each case infects, from daily counts."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from scipy import stats

from socialsim.arrays import Array
from socialsim.case_reports import CASE_DAYS
from socialsim.epidemic import growth_rate
from socialsim.estimate import Scale
from socialsim.fraction import Measurement
from socialsim.world import Groups

STEPS, TOLERANCE = 50, 1e-10


def early_growth(early: Array) -> float:
    """Return the daily growth rate at which a typical case replaces itself, from ``Epidemic.early``.

    It solves ``sum(infections[a] * exp(-rate * a)) = 1``. NaN if nobody is ever infected.
    """
    infections = early.sum(0)
    if not infections.sum() > 0:
        return np.nan
    days = np.arange(1, len(infections) + 1)
    return growth_rate(lambda rate: float(infections @ np.exp(-rate * days)), float(infections.sum()), 1e-13)


@dataclass(frozen=True)
class GrowthFit:
    """Fit a straight line to the logarithm of daily counts, over ``days`` days, by quasi-Poisson regression.

    The window starts on the day when the counts so far reach ``start``. With ``latest`` it is the last ``days`` days in
    the records. There is no estimate if the counts never reach ``start`` or the window does not fit.

    NaN at the end means days that are not known yet. A missing day before that is refused, because leaving it out would
    move later days, and counting it as 0 would make cases up.

    Counts may vary more than Poisson counts do. The error allows for that, but takes days as independent, which they are
    not in an outbreak. The p-value tests whether cases neither grow nor shrink.
    """

    start: int = 10
    days: int = 21
    latest: bool = False

    def __post_init__(self) -> None:
        """Refuse impossible windows."""
        if self.start < 1 or self.days < 3:
            raise ValueError("start must be at least 1, and days at least 3")

    def window(self, counts: Array) -> Array | None:
        """Return the counts to fit, one for each day in a row, or None if there are not enough."""
        missing = np.isnan(counts)
        known = counts[: len(counts) - int(missing[::-1].argmin())] if not missing.all() else counts[:0]
        if np.isnan(known).any():
            raise ValueError("a day is missing among the counts; use the days after it or supply its count")
        total = known.cumsum()
        if not len(known) or total[-1] < self.start:
            return None
        first = len(known) - self.days if self.latest else int(np.argmax(total >= self.start))
        return known[first : first + self.days] if 0 <= first <= len(known) - self.days else None

    def __call__(self, counts: Array) -> Measurement:
        """Return the daily growth factor."""
        failed = Measurement(np.nan, np.nan, np.nan, Scale.LOG)
        used = self.window(counts)
        # A line needs cases on at least two days.
        if used is None or np.count_nonzero(used) < 2:
            return failed
        design = np.c_[np.ones(self.days), np.arange(self.days) - (self.days - 1) / 2]
        line = np.array([np.log(used.mean()), 0.0])
        for _ in range(STEPS):
            mean = np.exp(design @ line)
            information = design.T @ (mean[:, None] * design)
            step = np.linalg.solve(information, design.T @ (used - mean))
            # Keep each step small enough for the exponential.
            line = line + step / max(1.0, float(np.abs(design @ step).max()) / 3)
            if np.abs(step).max() < TOLERANCE:
                break
        else:
            return failed
        mean = np.exp(design @ line)
        spread = max(float(((used - mean) ** 2 / mean).sum()) / (self.days - 2), 1.0)
        rate, error = float(line[1]), float((spread * np.linalg.inv(design.T @ (mean[:, None] * design))[1, 1]) ** 0.5)
        return Measurement(rate, error, float(2 * stats.norm.sf(abs(rate / error))), Scale.LOG)


@dataclass(frozen=True)
class InfectionsFit:
    """Turn growth into infections per case, given how long infections take to follow each other.

    ``interval`` holds the chances that someone is infected 1, 2, 3, ... days after the person who infected them. It is an
    assumption. Daily counts say nothing about it: fast growth can come from many infections per case or from quick ones.
    The error leaves out any doubt about ``interval``. The p-value is that of ``growth``.
    """

    interval: tuple[float, ...]
    growth: GrowthFit = field(default_factory=GrowthFit)

    def __post_init__(self) -> None:
        """Refuse impossible chances."""
        chance = np.asarray(self.interval, float)
        if chance.ndim != 1 or not chance.size or not np.all(chance >= 0) or not np.isclose(chance.sum(), 1):
            raise ValueError("interval must be chances that add up to 1")

    def __call__(self, counts: Array) -> Measurement:
        """Return infections per case."""
        found = self.growth(counts)
        days = np.arange(1, len(self.interval) + 1)
        discounted = np.asarray(self.interval, float) * np.exp(-found.point * days)
        # A small change in growth moves the logarithm by the discounted mean interval.
        slope = float(discounted @ days / discounted.sum())
        return Measurement(-float(np.log(discounted.sum())), slope * found.se, found.p, Scale.LOG)


def _counts(records: Array, groups: Groups) -> Array:
    if groups.actors != (CASE_DAYS,) or records.ndim != 1:
        raise TypeError(f"this question needs {CASE_DAYS}, from an EpidemicCell")
    return records


def _typical(expected: Array, groups: Groups) -> Array:
    if groups.actors != (CASE_DAYS,):
        raise TypeError(f"this question needs {CASE_DAYS}, from an EpidemicCell")
    if expected.ndim != 2:
        raise TypeError("daily counts hold no answer until a method interprets them; use Analysis(question, method).recorded(...)")
    return expected


@dataclass(frozen=True)
class DailyGrowth:
    """The factor by which new infections grow each day early on, before people run out. Below 1, they shrink."""

    needs_method: ClassVar[bool] = True

    @property
    def measure(self) -> str:
        """What the number is."""
        return "daily growth"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Array], Measurement]:
        """The estimator to use unless another is named."""
        return GrowthFit()

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return the daily counts."""
        return _counts(counts, groups)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the growth factor of a typical case's infections."""
        return float(np.exp(early_growth(_typical(expected, groups))))


@dataclass(frozen=True)
class EarlyInfections:
    """How many people a typical case infects early on, before people run out.

    Daily counts cannot answer this without an assumption, so an estimator must be named: see ``InfectionsFit``.
    """

    needs_method: ClassVar[bool] = True

    @property
    def measure(self) -> str:
        """What the number is."""
        return "infections per case"

    @property
    def scale(self) -> Scale:
        """Where bias and intervals are computed."""
        return Scale.LOG

    @property
    def estimator(self) -> Callable[[Array], Measurement]:
        """There is no default."""
        raise TypeError("EarlyInfections needs an InfectionsFit with an assumed interval between infections")

    def tables(self, counts: Array, groups: Groups) -> Array:
        """Return the daily counts."""
        return _counts(counts, groups)

    def value(self, expected: Array, groups: Groups) -> float:
        """Return the infections of a typical case."""
        return float(_typical(expected, groups).sum())
