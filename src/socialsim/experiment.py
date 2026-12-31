"""Repeat a study many times against a known truth and score its statistics."""

from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import numpy as np
from scipy import stats

from socialsim import rng
from socialsim.arrays import Array, Generator
from socialsim.engine import AggregateEngine, Engine
from socialsim.estimand import Estimand
from socialsim.estimate import Scale
from socialsim.manifest import describe, manifest
from socialsim.observe import Pipeline, complete_cases
from socialsim.world import Groups, World

LEVEL = 0.05
CHUNKS_PER_WORKER = 8


class Condition(Protocol):
    """Anything an experiment can repeat: it states its truth, and draws records of it."""

    @property
    def groups(self) -> Groups:
        """Names of the groups on each side."""
        ...

    def truth(self) -> Array:
        """Return expected true counts."""
        ...

    def recorded(self) -> Array:
        """Return expected records, in the same form."""
        ...

    def draw(self, generator: Generator) -> Array:
        """Return one random set of records, in the same form."""
        ...


@dataclass(frozen=True)
class Cell:
    """One condition: a world of events, how it is observed, and how it is simulated."""

    world: World
    pipeline: Pipeline = field(default_factory=Pipeline)
    engine: Engine = field(default_factory=AggregateEngine)

    @property
    def groups(self) -> Groups:
        """Names of the groups on each side."""
        return self.world.groups

    def truth(self) -> Array:
        """Return expected true events, [S, I, J]."""
        return self.world.expected()

    def recorded(self) -> Array:
        """Return expected records with both labels, [S, I, J]."""
        return complete_cases(self.pipeline.expected(self.world.expected()))

    def draw(self, generator: Generator) -> Array:
        """Return one random set of records with both labels, [S, I, J]."""
        return complete_cases(self.engine.draw(self.world, self.pipeline, generator).recorded)


@dataclass(frozen=True)
class Analysis:
    """An estimand and the estimator meant to recover it.

    ``estimator`` takes what ``estimand.tables`` returns and gives a point, its standard error and a p-value
    first. Default: the estimand's own. With more than one worker it must be an importable function, not a
    lambda.
    """

    estimand: Estimand
    estimator: Callable[[Any], tuple[Any, ...]] | None = None

    def __post_init__(self) -> None:
        """Name the default, so that the manifest records it."""
        if self.estimator is None:
            object.__setattr__(self, "estimator", self.estimand.estimator)

    def estimate(self, records: Array, groups: Groups) -> tuple[Any, ...]:
        """Return the point, its standard error and the p-value from one set of records."""
        estimator = self.estimator or self.estimand.estimator
        return estimator(self.estimand.tables(records, groups))[:3]

    def recorded(self, records: Array, groups: Groups) -> float:
        """Return the answer in unlimited records.

        Usually that is the estimand's value in them. An estimand whose records hold no answer until a method
        interprets them sets ``needs_method``, and then it is what this analysis finds.
        """
        if getattr(self.estimand, "needs_method", False):
            return self.estimand.scale.undo(self.estimate(records, groups)[0])
        return self.estimand.value(records, groups)


class Summary(NamedTuple):
    """How one analysis did in one cell.

    ``measure`` says what is estimated. ``truth`` is its true value and ``recorded`` is what unlimited records
    would show, to this analysis if methods can disagree about them. ``bias`` is the mean estimate minus the truth, on the log scale, or the logit scale for a
    single share. ``coverage`` is the share of 95% intervals that hold the truth. Both are NaN when the truth is
    undefined or at an end of the scale, such as an infinite dispersion or a share of 0, because no estimate can be
    near it. ``rejection`` is the share of p-values below the level.

    ``failed`` counts repetitions with no estimate, which the other columns leave out. ``no_error`` counts estimates
    without a standard error, which coverage leaves out. ``no_p`` counts estimates without a p-value, which rejection
    leaves out. A measure that never has a p-value, such as a single share or rate, has a NaN ``rejection`` and a
    ``no_p`` of 0, because nothing went wrong.
    """

    cell: str
    analysis: str
    measure: str
    truth: float
    recorded: float
    bias: float
    bias_mcse: float
    coverage: float
    rejection: float
    rejection_mcse: float
    failed: int
    no_error: int
    no_p: int


def _score(estimates: Array, truth: float, scale: Scale, level: float) -> tuple[float, float, float, float, float, int, int, int]:
    """Return the last eight fields of ``Summary``. Each figure uses every estimate that has what it needs."""
    found = estimates[np.isfinite(estimates[:, 0])]
    error, spread, p = found[:, 0] - scale.apply(truth), found[:, 1], found[:, 2]
    has_error, has_p = np.isfinite(spread), np.isfinite(p)
    bias = bias_mcse = coverage = rejection = rejection_mcse = np.nan
    if np.isfinite(scale.apply(truth)):
        if len(error) > 1:
            bias, bias_mcse = float(error.mean()), float(error.std(ddof=1) / len(error) ** 0.5)
        if has_error.sum() > 1:
            coverage = float((np.abs(error) <= stats.norm.ppf(0.975) * spread)[has_error].mean())
    if has_p.sum() > 1:
        rejection = float((p[has_p] < level).mean())
        rejection_mcse = float((rejection * (1 - rejection) / has_p.sum()) ** 0.5)
    no_p = int((~has_p).sum()) if has_p.any() else 0
    return bias, bias_mcse, coverage, rejection, rejection_mcse, len(estimates) - len(found), int((~has_error).sum()), no_p


def _show(value: float, form: str, missing: str = "-") -> str:
    return missing if np.isnan(value) else format(value, form)


@dataclass(frozen=True)
class Results:
    """Every estimate, [repetition, (point, se, p)] by (cell, analysis), with the truth and manifest.

    Points and standard errors are on the estimand's scale, ``estimands[analysis].scale``.
    """

    estimates: dict[tuple[str, str], Array]
    truth: dict[tuple[str, str], tuple[float, float]]
    estimands: dict[str, Estimand]
    manifest: dict[str, Any]

    def summary(self, level: float = LEVEL) -> list[Summary]:
        """Score every analysis in every cell."""
        rows = []
        for (cell, analysis), estimates in self.estimates.items():
            truth, recorded = self.truth[cell, analysis]
            estimand = self.estimands[analysis]
            rows.append(Summary(cell, analysis, estimand.measure, truth, recorded, *_score(estimates, truth, estimand.scale, level)))
        return rows

    def table(self, level: float = LEVEL) -> str:
        """Format the summary as text. The range after a rejection rate is its 95% simulation error.

        Bias is on the log scale, or the logit scale for a single share. A dash means that a figure does not exist.
        Estimates without an error or a p-value are shown beside the failures when there are any.
        """
        rows = [("cell", "analysis", "measure", "truth", "recorded", "bias", "coverage", "rejected", "failed")]
        for row in self.summary(level):
            values = (
                _show(row.truth, ".3f", "undefined"),
                _show(row.recorded, ".3f", "undefined"),
                _show(row.bias, "+.3f"),
                _show(row.coverage, ".1%"),
            )
            rejected = "-" if np.isnan(row.rejection) else f"{row.rejection:.1%} ±{1.96 * row.rejection_mcse:.1%}"
            partial = ", ".join(f"{count} {name}" for count, name in ((row.no_error, "no error"), (row.no_p, "no p")) if count)
            rows.append((row.cell, row.analysis, row.measure, *values, rejected, f"{row.failed} (+{partial})" if partial else str(row.failed)))
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        return "\n".join("  ".join(text.ljust(width) for text, width in zip(row, widths, strict=True)).rstrip() for row in rows)


@dataclass(frozen=True)
class Experiment:
    """Run every analysis on every cell, ``repetitions`` times.

    ``common_random_numbers`` reuses the same random numbers in every cell. Comparisons between cells get
    sharper, and the cells are no longer independent.
    """

    cells: Mapping[str, Condition]
    analyses: Mapping[str, Analysis]
    repetitions: int = 1000
    seed: int = 0
    common_random_numbers: bool = False

    def run(self, workers: int = 1) -> Results:
        """Run the experiment. The results do not depend on ``workers``."""
        repetitions = range(self.repetitions)
        if workers == 1:
            runs = [self._repetition(number) for number in repetitions]
        else:
            chunk = max(1, self.repetitions // (workers * CHUNKS_PER_WORKER))
            with ProcessPoolExecutor(workers) as pool:
                runs = list(pool.map(self._repetition, repetitions, chunksize=chunk))
        stacked = np.stack(runs)
        estimates, truth = {}, {}
        for row, (cell_name, cell) in enumerate(self.cells.items()):
            expected, records = cell.truth(), cell.recorded()
            for column, (name, analysis) in enumerate(self.analyses.items()):
                estimates[cell_name, name] = stacked[:, row, column]
                value = analysis.estimand.value(expected, cell.groups)
                truth[cell_name, name] = value, analysis.recorded(records, cell.groups)
        estimands = {name: analysis.estimand for name, analysis in self.analyses.items()}
        return Results(estimates, truth, estimands, self.manifest())

    def manifest(self) -> dict[str, Any]:
        """Return what is needed to rerun this experiment and to check that it is the same one."""
        return manifest(describe(self))

    def _repetition(self, number: int) -> Array:
        found = np.empty((len(self.cells), len(self.analyses), 3))
        for row, (name, cell) in enumerate(self.cells.items()):
            generator = rng.stream(self.seed, number, "draw", "" if self.common_random_numbers else name)
            records = cell.draw(generator)
            for column, analysis in enumerate(self.analyses.values()):
                found[row, column] = analysis.estimate(records, cell.groups)
        return found
