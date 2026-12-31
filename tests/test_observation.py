import numpy as np
import pytest

from observation_support import ASK, full_pipeline
from socialsim import (
    ActorLabelError,
    AgentEngine,
    AggregateEngine,
    MissingLabel,
    OddsRatio,
    Pipeline,
    Reporting,
    TargetLabelError,
    World,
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
    assert np.allclose(k.sum((-2, -1)), 1)
    assert (k >= 0).all()


def test_missing_label_rates():
    k = Pipeline((MissingLabel(actor=0.2, target=0.1),)).kernel(3, 3)[0]
    assert k[0, 1, 3, :].sum() == pytest.approx(0.2)
    assert k[0, 1, :, 3].sum() == pytest.approx(0.1)
    assert k[0, 1, 3, 3] == pytest.approx(0.02)


def test_uniform_and_one_sided_recording_do_not_bias_the_odds_ratio(world):
    # B and C are pooled and recorded at different rates, which is safe here because neither is tied to any target.
    for prob in (0.4, np.array([[0.9, 0.3, 0.6]] * 3), np.array([[0.9, 0.3, 0.6]] * 3).T):
        rows = ratio_by_stage(world, Pipeline((Reporting(prob),)), ASK)
        assert rows[1][1] == pytest.approx(rows[0][1])


def one_table(events, targets=("X", "Y")):
    return World.create("ABC", 1, [1, 1, 1], np.ones(len(targets)), affinity=events, target_groups=targets)


def test_loss_by_actor_does_not_cancel_when_pooled_actors_lose_different_shares():
    mixed = one_table([[40, 40], [50, 10], [10, 50]])
    loses_b = Pipeline((Reporting(np.array([[1], [0.2], [1]])),))
    (_, true), (_, recorded) = ratio_by_stage(mixed, loses_b, OddsRatio("A", "X", actors_counted=("A", "B")))
    assert true == pytest.approx(0.2)
    assert recorded == pytest.approx(true)
    (_, true), (_, recorded) = ratio_by_stage(mixed, loses_b, OddsRatio("A", "X"))
    assert true == pytest.approx(1)
    assert recorded == pytest.approx(40 / 40 * (10 * 0.2 + 50) / (50 * 0.2 + 10))
    assert recorded == pytest.approx(2.6)


TIED = [[40, 40, 5], [50, 10, 20], [10, 50, 30]]  # Every pair of groups is associated.
BY_ACTOR, BY_TARGET = np.array([[0.9], [0.2], [0.7]]), np.array([0.9, 0.2, 0.7])


@pytest.mark.parametrize(
    ("counted", "versus", "prob", "cancels"),
    [
        (("A", "B"), ("Y",), BY_ACTOR, True),
        (("A", "B"), ("Y",), BY_TARGET, True),
        (None, ("Y",), BY_TARGET, True),  # Pooling actors is harmless when loss depends on the target.
        (("A", "B"), None, BY_ACTOR, True),
        (None, ("Y",), BY_ACTOR, False),
        (("A", "B"), None, BY_TARGET, False),
        (None, None, np.array([[0.9], [0.2], [0.2]]), True),  # The pooled actors lose the same share.
        (None, None, np.array([0.9, 0.2, 0.2]), True),
    ],
)
def test_one_sided_loss_cancels_unless_groups_with_different_losses_are_pooled(counted, versus, prob, cancels):
    question = OddsRatio("A", "X", versus=versus, actors_counted=counted)
    (_, true), (_, recorded) = ratio_by_stage(one_table(TIED, ("X", "Y", "Z")), Pipeline((Reporting(prob),)), question)
    assert (recorded == pytest.approx(true)) == cancels


def test_one_sided_loss_cancels_when_the_pooled_groups_have_the_same_mix():
    same_mix = one_table([[40, 40], [50, 10], [25, 5]])
    (_, true), (_, recorded) = ratio_by_stage(same_mix, Pipeline((Reporting(BY_ACTOR),)), OddsRatio("A", "X"))
    assert recorded == pytest.approx(true) != pytest.approx(1)


def test_loss_that_differs_between_strata_matters_only_if_they_are_merged():
    world = World.create("AB", [100, 100], [[0.8, 0.2], [0.3, 0.7]], [[0.7, 0.3], [0.2, 0.8]], target_groups=["X", "Y"])
    by_stratum = Pipeline((Reporting(np.array([0.9, 0.2])[:, None, None]),))
    (_, true), (_, recorded) = ratio_by_stage(world, by_stratum, OddsRatio("A", "X"))
    assert recorded == pytest.approx(true) == pytest.approx(1)
    (_, true), (_, recorded) = ratio_by_stage(world, by_stratum, OddsRatio("A", "X", within=np.zeros(2)))
    assert recorded != pytest.approx(true, rel=0.1)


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


def test_error_rates_can_differ_between_strata(world):
    mu, r = world.expected(), np.random.default_rng(8)
    prob, missing = r.uniform(0.2, 0.9, (6, 3, 3)), r.uniform(0, 0.4, (6, 3, 3))
    noise = 0.8 * np.eye(3) + 0.2 * r.dirichlet([1, 1, 1], (6, 3, 3))
    varying = Pipeline((Reporting(prob), ActorLabelError(noise), TargetLabelError(np.eye(3)), MissingLabel(target=missing)))
    together = varying.expected(mu)
    for s in range(6):
        alone = Pipeline((Reporting(prob[s]), ActorLabelError(noise[s]), MissingLabel(target=missing[s])))
        assert np.allclose(together[s], alone.expected(mu[s : s + 1])[0])


def test_the_number_of_strata_must_match(world):
    pipe = Pipeline((Reporting(np.full((4, 3, 3), 0.5)),))
    with pytest.raises(ValueError, match="4 strata, but the world has 6"):
        pipe.expected(world.expected())
    for engine in (AggregateEngine(), AgentEngine()):
        with pytest.raises(ValueError, match="4 strata, but the world has 6"):
            engine.draw(world, pipe, np.random.default_rng(0))
