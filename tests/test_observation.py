import numpy as np
import pytest

from observation_support import ASK, full_pipeline
from socialsim import (
    ActorLabelError,
    MissingLabel,
    Pipeline,
    Reporting,
    complete_cases,
    equivalent_null,
    mantel_haenszel,
    ratio_by_stage,
    recording_ratio_to_explain,
)


def test_perfect_observation_changes_nothing(world):
    mu = world.expected()
    assert np.allclose(complete_cases(Pipeline().expected(mu)), mu)


def test_only_reporting_loses_events():
    k = Pipeline(full_pipeline().stages[1:]).kernel(3, 3)
    assert np.allclose(k.sum((2, 3)), 1)
    assert (k >= 0).all()


def test_missing_label_rates():
    k = Pipeline((MissingLabel(actor=0.2, target=0.1),)).kernel(3, 3)
    assert k[0, 1, 3, :].sum() == pytest.approx(0.2)
    assert k[0, 1, :, 3].sum() == pytest.approx(0.1)
    assert k[0, 1, 3, 3] == pytest.approx(0.02)


def test_uniform_and_one_sided_recording_do_not_bias_the_odds_ratio(world):
    for prob in (0.4, np.array([[0.9, 0.3, 0.6]] * 3), np.array([[0.9, 0.3, 0.6]] * 3).T):
        rows = ratio_by_stage(world, Pipeline((Reporting(prob),)), ASK)
        assert rows[1][1] == pytest.approx(rows[0][1])


def test_pair_dependent_recording_biases_by_exactly_the_recording_ratio(world):
    r = np.ones((3, 3)) * 0.5
    r[0, 1] = 0.75  # A->B recorded 1.5 times as often
    rows = ratio_by_stage(world, Pipeline((Reporting(r),)), ASK)
    assert rows[1][1] / rows[0][1] == pytest.approx(1.5)


def test_label_error_that_depends_on_the_target_creates_association(world):
    null = world.with_affinity(np.ones((3, 3)))
    c = np.stack([np.eye(3)] * 3)
    c[2, 0] = [0.7, 0, 0.3]  # actor A mislabeled only when the target is C
    rows = ratio_by_stage(null, Pipeline((ActorLabelError(c),)), ASK)
    assert rows[0][1] == pytest.approx(1)
    assert rows[1][1] > 1.3


def test_equivalent_null_has_identical_records_but_no_association(world):
    pipe = full_pipeline()
    null, other = equivalent_null(world, pipe)
    assert np.allclose(pipe.expected(world.expected()), other.expected(null.expected()))
    assert ASK.value(world.expected(), world.groups) == pytest.approx(1.6)
    assert ASK.value(null.expected(), null.groups) == pytest.approx(1.0)


def test_tipping_point_is_the_estimate():
    est = mantel_haenszel(np.array([[[30, 20], [25, 40]]]))
    tip = recording_ratio_to_explain(est)
    assert tip.low < tip.ratio == est.odds_ratio < tip.high


def test_invalid_probabilities_are_rejected():
    with pytest.raises(ValueError):
        Pipeline((Reporting(1.2),)).kernel(3, 3)
    with pytest.raises(ValueError):
        Pipeline((ActorLabelError(np.ones((3, 3)) / 2),)).kernel(3, 3)
