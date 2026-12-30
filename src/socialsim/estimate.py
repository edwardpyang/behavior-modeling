"""Estimators: how a study tries to learn its estimand from [S, 2, 2] tables."""

from enum import StrEnum
from typing import NamedTuple, Protocol

import numpy as np
from scipy import stats
from scipy.special import gammaln

from socialsim.arrays import Array

NEWTON_TOLERANCE = 1e-10
NEWTON_STEPS = 100


class Scale(StrEnum):
    """Where an estimate's error is treated as normal. Bias and intervals are computed there."""

    LOG = "log"
    LOGIT = "logit"

    def apply(self, value: float) -> float:
        """Return *value* on this scale. The ends of the scale become infinite."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.log(value) if self is Scale.LOG else np.log(value) - np.log1p(-value))

    def undo(self, point: float) -> float:
        """Return a point on this scale as an ordinary number."""
        return float(np.exp(point) if self is Scale.LOG else 1 / (1 + np.exp(-point)))


class Estimate(NamedTuple):
    """A log odds ratio, its standard error, and a two-sided p-value against no association."""

    log_or: float
    se: float
    p: float

    @property
    def odds_ratio(self) -> float:
        """The estimate on the ratio scale."""
        return float(np.exp(self.log_or))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Return a Wald interval for the odds ratio."""
        half = stats.norm.ppf(0.5 + level / 2) * self.se
        return float(np.exp(self.log_or - half)), float(np.exp(self.log_or + half))


NOT_ESTIMABLE = Estimate(np.nan, np.nan, np.nan)


class Association(NamedTuple):
    """A chi-square test of any association."""

    statistic: float
    df: int
    p: float


class Estimator(Protocol):
    """Anything that turns stratified 2x2 tables into an estimate. Return NOT_ESTIMABLE, never raise, on sparse data."""

    def __call__(self, tables: Array) -> Estimate:
        """Estimate the common log odds ratio."""
        ...


def _informative(tables: Array) -> Array:
    """Drop strata with an empty row or column, which say nothing about the odds ratio."""
    if isinstance(tables, tuple):
        raise TypeError("this estimator needs [S, 2, 2] tables from an OddsRatio; use standardized for a Share or a Rate")
    table = np.asarray(tables, float)
    informative: Array = table[(table.sum(1) > 0).all(1) & (table.sum(2) > 0).all(1)]
    return informative


def mantel_haenszel_ratio(tables: Array) -> float:
    """Return the Mantel-Haenszel odds ratio, or NaN when it is zero, infinite or undefined."""
    table = _informative(tables)
    total = table.sum((1, 2))
    concordant = (table[:, 0, 0] * table[:, 1, 1] / total).sum()
    discordant = (table[:, 0, 1] * table[:, 1, 0] / total).sum()
    return float(concordant / discordant) if concordant > 0 and discordant > 0 else np.nan


def mantel_haenszel(tables: Array) -> Estimate:
    """Mantel-Haenszel ratio, Robins-Breslow-Greenland standard error, uncorrected CMH p-value."""
    table = _informative(tables)
    ratio = mantel_haenszel_ratio(table)
    if np.isnan(ratio):
        return NOT_ESTIMABLE
    a, b, c, d = table[:, 0, 0], table[:, 0, 1], table[:, 1, 0], table[:, 1, 1]
    n = a + b + c + d
    concordant, discordant = a * d / n, b * c / n
    diagonal, off_diagonal = (a + d) / n, (b + c) / n
    up, down = concordant.sum(), discordant.sum()
    variance = (
        (diagonal * concordant).sum() / (2 * up**2)
        + (diagonal * discordant + off_diagonal * concordant).sum() / (2 * up * down)
        + (off_diagonal * discordant).sum() / (2 * down**2)
    )
    expected = (a + b) * (a + c) / n
    null_variance = (a + b) * (c + d) * (a + c) * (b + d) / (n**2 * (n - 1))
    statistic = (a - expected).sum() ** 2 / null_variance.sum()
    return Estimate(float(np.log(ratio)), float(np.sqrt(variance)), float(stats.chi2.sf(statistic, 1)))


def conditional_logit(tables: Array) -> Estimate:
    """Conditional maximum likelihood for one binary exposure, with a Wald p-value."""
    table = np.rint(_informative(tables)).astype(int)
    if not len(table):
        return NOT_ESTIMABLE
    observed = table[:, 0, 0]
    first, second, column = table[:, 0].sum(1), table[:, 1].sum(1), table[:, :, 0].sum(1)
    low, high = np.maximum(0, column - second), np.minimum(first, column)
    if observed.sum() in (low.sum(), high.sum()):
        return NOT_ESTIMABLE  # The estimate is at infinity.

    # Lay every stratum's possible counts end to end, so one pass covers them all.
    width = high - low + 1
    start = np.r_[0, np.cumsum(width)[:-1]]
    owner = np.repeat(np.arange(len(table)), width)
    count = np.arange(width.sum()) - start[owner] + low[owner]
    log_weight = -(
        gammaln(count + 1)
        + gammaln(first[owner] - count + 1)
        + gammaln(column[owner] - count + 1)
        + gammaln(second[owner] - column[owner] + count + 1)
    )

    def moments(log_or: float) -> tuple[float, float]:
        tilted = log_weight + log_or * count
        weight = np.exp(tilted - np.maximum.reduceat(tilted, start)[owner])
        total = np.add.reduceat(weight, start)
        mean = np.add.reduceat(weight * count, start) / total
        square = np.add.reduceat(weight * count * count, start) / total
        return float(mean.sum()), float((square - mean**2).sum())

    log_or = float(np.nan_to_num(np.log(mantel_haenszel_ratio(table))))
    for _ in range(NEWTON_STEPS):
        mean, information = moments(log_or)
        step = float(np.clip((observed.sum() - mean) / information, -1, 1))
        log_or += step
        if abs(step) < NEWTON_TOLERANCE:
            error = moments(log_or)[1] ** -0.5
            return Estimate(log_or, error, float(2 * stats.norm.sf(abs(log_or / error))))
    return NOT_ESTIMABLE


def generalized_cmh(counts: Array) -> Association:
    """Test any association between actor and target within strata, from [S, I, J] counts."""
    table = np.asarray(counts, float)
    table = table[table.sum((1, 2)) > 1]
    table = table[:, table.sum((0, 2)) > 0][:, :, table.sum((0, 1)) > 0]
    rows, columns = table.shape[1] - 1, table.shape[2] - 1
    if min(rows, columns) < 1:
        raise ValueError("need at least two actor groups and two target groups")
    total, row, column = table.sum((1, 2)), table.sum(2), table.sum(1)
    expected = row[:, :, None] * column[:, None, :] / total[:, None, None]
    difference = (table - expected).sum(0)[:rows, :columns].ravel()

    def spread(margin: Array, size: int) -> Array:
        diagonal = np.einsum("s,sa,ab->sab", total, margin, np.eye(margin.shape[1]))
        full: Array = diagonal - np.einsum("sa,sb->sab", margin, margin)
        return full[:, :size, :size]

    scale = 1 / (total**2 * (total - 1))
    covariance = np.einsum("s,sab,scd->acbd", scale, spread(row, rows), spread(column, columns))
    covariance = covariance.reshape(rows * columns, rows * columns)
    statistic = float(difference @ np.linalg.pinv(covariance) @ difference)
    df = int(np.linalg.matrix_rank(covariance))
    return Association(statistic, df, float(stats.chi2.sf(statistic, df)))
