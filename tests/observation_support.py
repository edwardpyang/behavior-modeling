"""A pipeline with every kind of error, shared by the tests."""

import numpy as np

from socialsim import ActorLabelError, MissingLabel, OddsRatio, Pipeline, Reporting, TargetLabelError

ASK = OddsRatio("A", "B", versus=("C",))


def full_pipeline():
    r = np.random.default_rng(5)

    def noise():
        return 0.85 * np.eye(3) + 0.15 * r.dirichlet([1, 1, 1], (3, 3))

    return Pipeline(
        (
            Reporting(r.uniform(0.3, 0.9, (3, 3))),
            ActorLabelError(noise()),
            TargetLabelError(noise()),
            MissingLabel(actor=r.uniform(0, 0.3, (3, 3)), target=0.05),
        )
    )
