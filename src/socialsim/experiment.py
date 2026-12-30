"""Repeat a study many times against a known truth and score its statistics."""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from scipy import stats

from socialsim import rng
from socialsim.arrays import Array
from socialsim.engine import AggregateEngine, Engine
from socialsim.estimand import OddsRatio
from socialsim.estimate import Estimator, mantel_haenszel
from socialsim.manifest import describe, manifest
from socialsim.observe import Pipeline, complete_cases
from socialsim.world import World

LEVEL = 0.05
CHUNKS_PER_WORKER = 8


@dataclass(frozen=True)
class Cell:
    """One condition: a world, how it is observed, and how it is simulated."""

    world: World
    pipeline: Pipeline = field(default_factory=Pipeline)
    engine: Engine = field(default_factory=AggregateEngine)


@dataclass(frozen=True)
class Analysis:
    """An estimand and the estimator meant to recover it.

    With more than one worker the estimator must be an importable function, not a lambda.
    """

    estimand: OddsRatio
    estimator: Estimator = mantel_haenszel


class Summary(NamedTuple):
    """How one analysis did in one cell.

    ``truth`` is the true odds ratio and ``recorded`` is what unlimited records would show. ``bias`` is the
    mean log estimate minus the log truth. ``coverage`` is the share of 95% intervals that hold the truth.
    ``rejection`` is the share of p-values below the level. ``failed`` counts repetitions with no
    estimate, which the other columns leave out.
    """

    cell: str
    analysis: str
    truth: float
    recorded: float
    bias: float
    bias_mcse: float
    coverage: float
    rejection: float
    rejection_mcse: float
    failed: int


def _score(estimates: Array, truth: float, level: float) -> tuple[float, float, float, float, float]:
    count = len(estimates)
    if count < 2:
        return (np.nan,) * 5
    error = estimates[:, 0] - np.log(truth)
    covered = np.abs(error) <= stats.norm.ppf(0.975) * estimates[:, 1]
    rejection = float((estimates[:, 2] < level).mean())
    return (
        float(error.mean()),
        float(error.std(ddof=1) / count**0.5),
        float(covered.mean()),
        rejection,
        float((rejection * (1 - rejection) / count) ** 0.5),
    )


@dataclass(frozen=True)
class Results:
    """Every estimate, [repetition, (log_or, se, p)] by (cell, analysis), with the truth and manifest."""

    estimates: dict[tuple[str, str], Array]
    truth: dict[tuple[str, str], tuple[float, float]]
    manifest: dict[str, Any]

    def summary(self, level: float = LEVEL) -> list[Summary]:
        """Score every analysis in every cell."""
        rows = []
        for (cell, analysis), estimates in self.estimates.items():
            truth, recorded = self.truth[cell, analysis]
            usable = estimates[np.isfinite(estimates).all(1)]
            rows.append(Summary(cell, analysis, truth, recorded, *_score(usable, truth, level), len(estimates) - len(usable)))
        return rows

    def table(self, level: float = LEVEL) -> str:
        """Format the summary as text. The range after a rejection rate is its 95% simulation error."""
        rows = [("cell", "analysis", "true OR", "recorded OR", "bias (log)", "coverage", "rejected", "failed")]
        for row in self.summary(level):
            rejected = f"{row.rejection:.1%} ±{1.96 * row.rejection_mcse:.1%}"
            shown = (f"{row.truth:.3f}", f"{row.recorded:.3f}", f"{row.bias:+.3f}", f"{row.coverage:.1%}", rejected)
            rows.append((row.cell, row.analysis, *shown, str(row.failed)))
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        return "\n".join("  ".join(text.ljust(width) for text, width in zip(row, widths, strict=True)).rstrip() for row in rows)


@dataclass(frozen=True)
class Experiment:
    """Run every analysis on every cell, ``repetitions`` times.

    ``common_random_numbers`` reuses the same random numbers in every cell. Comparisons between cells get
    sharper, and the cells are no longer independent.
    """

    cells: Mapping[str, Cell]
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
            expected = cell.world.expected()
            records = complete_cases(cell.pipeline.expected(expected))
            for column, (name, analysis) in enumerate(self.analyses.items()):
                estimates[cell_name, name] = stacked[:, row, column]
                value = analysis.estimand.value
                truth[cell_name, name] = value(expected, cell.world.groups), value(records, cell.world.groups)
        return Results(estimates, truth, self.manifest())

    def manifest(self) -> dict[str, Any]:
        """Return what is needed to rerun this experiment and to check that it is the same one."""
        return manifest(describe(self))

    def _repetition(self, number: int) -> Array:
        found = np.empty((len(self.cells), len(self.analyses), 3))
        for row, (name, cell) in enumerate(self.cells.items()):
            generator = rng.stream(self.seed, number, "draw", "" if self.common_random_numbers else name)
            records = complete_cases(cell.engine.draw(cell.world, cell.pipeline, generator).recorded)
            for column, analysis in enumerate(self.analyses.values()):
                found[row, column] = analysis.estimator(analysis.estimand.tables(records, cell.world.groups))
        return found
