"""What the records cannot tell you, however many you collect."""

from typing import NamedTuple

import numpy as np

from socialsim.estimand import Estimand
from socialsim.estimate import Estimate
from socialsim.observe import Pipeline, Reporting, complete_cases
from socialsim.world import World


class TippingPoint(NamedTuple):
    """The recording ratio that explains an estimate, and the ones that explain its interval's ends."""

    ratio: float
    low: float
    high: float


def recording_ratio_to_explain(estimate: Estimate, level: float = 0.95) -> TippingPoint:
    """Return the unequal recording that would produce the whole estimate if the true odds ratio were 1.

    The ratio is ``(r[A, T] / r[other, T]) / (r[A, V] / r[other, V])``, where ``r`` is the chance that a
    pair's event is recorded, T is the target and V the comparison group. Recording multiplies the odds
    ratio by exactly this ratio if every stratum has the same odds ratio, and if groups pooled under "other"
    or under V are recorded at the same rate. Then a gap that depends on the actor only, or on the target only,
    cancels out. If pooled groups are recorded at different rates, even such a gap can move the odds ratio.
    """
    return TippingPoint(estimate.odds_ratio, *estimate.interval(level))


def bounds_given_recording(estimate: Estimate, max_ratio: float) -> tuple[float, float]:
    """Return the range of true odds ratios if the recording ratio could be 1/max_ratio to max_ratio.

    This covers unequal recording only. It leaves out sampling error and label error. The ratio is the one that
    ``recording_ratio_to_explain`` describes, with the same conditions on pooled groups.
    """
    if max_ratio < 1:
        raise ValueError("max_ratio must be at least 1")
    return estimate.odds_ratio / max_ratio, estimate.odds_ratio * max_ratio


def equivalent_null(world: World, pipeline: Pipeline) -> tuple[World, Pipeline]:
    """Return a world with no association whose records have exactly the same expected counts.

    It moves all of ``affinity`` into a reporting stage. When events are independent, records alone can
    never separate the two worlds; only outside information about reporting can.
    """
    largest = float(world.affinity.max())
    null = world.with_affinity(np.ones_like(world.affinity)).scaled(largest)
    return null, Pipeline((Reporting(world.affinity / largest), *pipeline.stages))


def ratio_by_stage(world: World, pipeline: Pipeline, estimand: Estimand) -> list[tuple[str, float]]:
    """Return the estimand's value after each stage, with unlimited data. The first row is the truth.

    How much each stage contributes depends on the order of the stages, because their effects interact.
    """
    truth = world.expected()
    rows = [("truth", estimand.value(truth, world.groups))]
    for count, stage in enumerate(pipeline.stages, 1):
        records = complete_cases(Pipeline(pipeline.stages[:count]).expected(truth))
        rows.append((type(stage).__name__, estimand.value(records, world.groups)))
    return rows
