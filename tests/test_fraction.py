import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.stats.rates import confint_poisson_2indep
from statsmodels.stats.rates import test_poisson_2indep as poisson_test

from socialsim import (
    ActorLabelError,
    AgentEngine,
    Analysis,
    Cell,
    Experiment,
    Groups,
    OddsRatio,
    Pipeline,
    Rate,
    Reporting,
    Scale,
    Share,
    World,
    conditional_logit,
    mantel_haenszel,
    ratio_by_stage,
    standardized,
)

SIDES = Groups(("yes", "no"), ("X", "Y", "Z"))
COUNTS = np.array([[[30, 12, 5], [70, 48, 9]], [[8, 40, 6], [22, 60, 4]]], float)
PEOPLE = np.array([[1000, 800, 90], [500, 2000, 60]], float)
STANDARD = np.array([3.0, 1.0])


def test_shares_and_rates_by_hand():
    assert Share("yes", "X").value(COUNTS, SIDES) == pytest.approx(38 / 130)
    assert Share("yes", "X", versus=("Y", "Z")).value(COUNTS, SIDES) == pytest.approx((38 / 130) / (63 / 184))
    assert Share("yes", "X", standard=STANDARD).value(COUNTS, SIDES) == pytest.approx(0.75 * 30 / 100 + 0.25 * 8 / 30)
    assert Rate("X", PEOPLE).value(COUNTS, SIDES) == pytest.approx(130 / 1500)
    assert Rate("X", PEOPLE.sum(0)).value(COUNTS, SIDES) == pytest.approx(130 / 1500)
    assert Rate("X", PEOPLE, actor="yes", per=1000, standard=STANDARD).value(COUNTS, SIDES) == pytest.approx(0.75 * 30 + 0.25 * 16)
    assert Rate("X", PEOPLE, versus=("Y", "Z")).value(COUNTS, SIDES) == pytest.approx((130 / 1500) / (184 / 2950))


def test_actors_counted_changes_the_whole():
    groups = Groups(("a", "b", "c"), ("X",))
    counts = np.array([[[10], [30], [60]]], float)
    assert Share("a", "X").value(counts, groups) == pytest.approx(0.1)
    assert Share("a", "X", actors_counted=("a", "b")).value(counts, groups) == pytest.approx(0.25)


def test_one_share_matches_a_logistic_model():
    found = standardized(Share("yes", "X").tables(COUNTS, SIDES))
    model = sm.GLM([[38, 92]], [[1.0]], family=sm.families.Binomial()).fit(tol=1e-12)
    assert found.point == pytest.approx(model.params[0])
    assert found.se == pytest.approx(model.bse[0])
    assert found.interval() == pytest.approx(tuple(1 / (1 + np.exp(-model.conf_int()[0]))))
    assert np.isnan(found.p)


def test_one_rate_matches_a_poisson_model():
    found = standardized(Rate("X", PEOPLE).tables(COUNTS, SIDES))
    model = sm.GLM([130], [[1.0]], family=sm.families.Poisson(), exposure=[1500]).fit(tol=1e-12)
    assert found.interval() == pytest.approx(tuple(np.exp(model.conf_int()[0])))


def test_ratios_match_statsmodels():
    share = standardized(Share("yes", "X", versus=("Y",)).tables(COUNTS, SIDES))
    assert share.interval() == pytest.approx(confint_proportions_2indep(38, 130, 52, 160, compare="ratio", method="log"))
    rate = standardized(Rate("X", PEOPLE, versus=("Y",)).tables(COUNTS, SIDES))
    assert rate.interval() == pytest.approx(confint_poisson_2indep(130, 1500, 160, 2800, method="wald-log"))
    assert rate.p == pytest.approx(poisson_test(130, 1500, 160, 2800, method="wald-log").pvalue)
    assert rate.p < 0.01


def test_the_unit_moves_the_rate_and_not_its_error():
    one, many = (standardized(Rate("X", PEOPLE, per=per).tables(COUNTS, SIDES)) for per in (1, 1000))
    assert many.value == pytest.approx(1000 * one.value)
    assert many.se == pytest.approx(one.se)


@pytest.mark.parametrize("scale", list(Scale))
def test_scales_undo_themselves(scale):
    assert scale.undo(scale.apply(0.3)) == pytest.approx(0.3)


def test_no_estimate_without_data_to_support_one():
    empty = COUNTS.copy()
    empty[0, :, 0] = 0
    # A stratum that has weight and no events is not dropped. Pooled, the other stratum answers.
    assert np.isnan(standardized(Share("yes", "X", standard=STANDARD).tables(empty, SIDES)).point)
    assert standardized(Share("yes", "X", standard=np.array([0.0, 1.0])).tables(empty, SIDES)).value == pytest.approx(8 / 30)
    assert standardized(Share("yes", "X").tables(empty, SIDES)).value == pytest.approx(8 / 30)
    certain = COUNTS.copy()
    certain[:, :, 0] = [[4, 0], [0, 4]]
    # Shares of 1 and 0 leave no spread to measure, which is not certainty.
    assert np.isnan(standardized(Share("yes", "X", standard=STANDARD).tables(certain, SIDES)).se)
    certain[:, 0, 0] = 0
    for question in (Share("yes", "X"), Rate("X", PEOPLE, actor="yes")):
        assert np.isnan(standardized(question.tables(certain, SIDES)).point)
        assert question.value(certain, SIDES) == 0


@pytest.mark.parametrize(
    ("question", "message"),
    [
        (Share("maybe", "X", actors_counted=("maybe", "no")), "unknown group"),
        (Share("yes", "W"), "unknown group"),
        (Share("yes", "X", versus=("X",)), "other target groups"),
        (Share("yes", "X", actors_counted=("no",)), "actor must be"),
        (Share("yes", "X", standard=np.ones(3)), "one weight per stratum"),
        (Share("yes", "X", standard=np.zeros(2)), "positive total"),
        (Rate("X", np.ones(2)), "population must have shape"),
        (Rate("X", -PEOPLE), "non-negative"),
        (Rate("X", PEOPLE.sum(0), standard=STANDARD), "each stratum"),
    ],
)
def test_bad_questions_are_refused(question, message):
    with pytest.raises(ValueError, match=message):
        question.value(COUNTS, SIDES)


def test_estimators_for_the_other_kind_of_question_are_refused():
    with pytest.raises(TypeError, match="for an OddsRatio"):
        Analysis(OddsRatio("yes", "X"), standardized).estimate(COUNTS, SIDES)
    for estimator in (mantel_haenszel, conditional_logit):
        with pytest.raises(TypeError, match="use standardized"):
            Analysis(Share("yes", "X", versus=("Y",)), estimator).estimate(COUNTS, SIDES)


def test_loss_by_target_leaves_shares_alone_and_loss_by_actor_does_not(world):
    share, odds = Share("A", "B"), OddsRatio("A", "B")
    by_target = Pipeline((Reporting(np.array([0.9, 0.3, 0.6])),))
    truth, recorded = (value for _, value in ratio_by_stage(world, by_target, share))
    assert recorded == pytest.approx(truth)

    kept = np.array([0.4, 0.8, 0.8])
    by_actor = Pipeline((Reporting(kept[:, None]),))
    (_, truth), (_, recorded) = ratio_by_stage(world, by_actor, share)
    # Losing half of A's events, relative to others, halves the odds of the share.
    assert recorded / (1 - recorded) == pytest.approx(0.5 * truth / (1 - truth))
    (_, truth), (_, recorded) = ratio_by_stage(world, by_actor, odds)
    assert recorded == pytest.approx(truth)


def test_loss_by_target_moves_a_share_when_groups_or_strata_with_different_losses_are_pooled():
    by_target = Pipeline((Reporting(np.array([0.9, 0.3, 0.6])),))
    tied = World.create(["yes", "no"], 1, [1, 1], [1, 1, 1], affinity=COUNTS[0], target_groups=SIDES.targets)
    for versus, cancels in ((("Y",), True), (("Y", "Z"), False)):
        (_, truth), (_, recorded) = ratio_by_stage(tied, by_target, Share("yes", "X", versus=versus))
        assert (recorded == pytest.approx(truth)) == cancels

    strata = World.create(["yes", "no"], [1, 1], [1, 1], [1, 1, 1], affinity=COUNTS, target_groups=SIDES.targets)
    by_stratum = Pipeline((Reporting(np.array([[[0.9, 0.3, 0.6]], [[0.2, 0.3, 0.6]]])),))
    for standard, cancels in ((STANDARD, True), (None, False)):
        (_, truth), (_, recorded) = ratio_by_stage(strata, by_stratum, Share("yes", "X", standard=standard))
        assert (recorded == pytest.approx(truth)) == cancels


def test_a_rate_falls_by_exactly_what_is_not_reported(world):
    rate = Rate("B", np.array([5000.0, 4000.0, 3000.0]), versus=("C",))
    (_, truth), (_, recorded) = ratio_by_stage(world, Pipeline((Reporting(np.array([1, 0.3, 0.6])),)), rate)
    assert recorded == pytest.approx(truth / 2)


def questions(world):
    people, standard = np.full((6, 3), 9_000.0), np.array([5.0, 1, 1, 1, 1, 3])
    return {
        "share": Share("A", "B"),
        "share, standardized": Share("A", "B", standard=standard),
        "share ratio, standardized": Share("A", "B", versus=("C",), standard=standard),
        "rate": Rate("B", people, actor="A"),
        "rate, standardized": Rate("B", people, actor="A", standard=standard),
        "rate ratio, standardized": Rate("B", people, versus=("A", "C"), standard=standard),
    }


def test_intervals_and_errors_are_right_when_records_are(world):
    asked = questions(world)
    results = Experiment({"clean": Cell(world)}, {name: Analysis(question) for name, question in asked.items()}, 2000, seed=4).run()
    for row in results.summary():
        estimates = results.estimates["clean", row.analysis]
        assert row.measure == row.analysis.split(",")[0]
        assert row.failed == 0
        assert 0.935 < row.coverage < 0.965, row
        assert abs(row.bias) < 4 * row.bias_mcse, row
        assert estimates[:, 0].std(ddof=1) == pytest.approx(np.sqrt((estimates[:, 1] ** 2).mean()), rel=0.06)
        assert np.isnan(row.rejection) == ("ratio" not in row.measure)


def test_wrong_labels_show_as_a_gap_in_the_summary(world):
    wrong = Pipeline((ActorLabelError(np.array([[0.7, 0.3, 0], [0, 1, 0], [0, 0, 1]])),))
    results = Experiment({"wrong": Cell(world, wrong)}, {"share": Analysis(Share("A", "B"))}, 200, seed=5).run()
    row = results.summary()[0]
    assert row.recorded == pytest.approx(0.7 * row.truth)
    assert row.coverage < 0.05
    line = results.table().splitlines()[1]
    assert " share " in line
    assert " - " in line


def test_repeat_people_with_habits_break_a_share_too(world):
    engines = {
        "independent": Cell(world),
        "habits": Cell(world, engine=AgentEngine(persistent="target", habit=1.0, concentration=0.2, events_per_person=5)),
    }
    results = Experiment(engines, {"share": Analysis(Share("A", "B"))}, 400, seed=6).run()
    independent, habits = results.summary()
    assert independent.coverage > 0.92
    assert habits.coverage < 0.8
    assert abs(habits.bias) < 0.05


def test_workers_do_not_change_shares_or_rates(world):
    analyses = {name: Analysis(question) for name, question in questions(world).items()}
    one, two = (Experiment({"x": Cell(world)}, analyses, 20, seed=7).run(workers) for workers in (1, 2))
    assert all(np.array_equal(one.estimates[key], two.estimates[key], equal_nan=True) for key in one.estimates)


def test_the_manifest_names_the_estimator_and_the_standard(world):
    config = Experiment({"x": Cell(world)}, {"s": Analysis(Share("A", "B", standard=np.arange(6.0)))}).manifest()["config"]
    assert config["analyses"]["s"]["estimator"] == "socialsim.fraction.standardized"
    assert config["analyses"]["s"]["estimand"]["standard"] == [0, 1, 2, 3, 4, 5]
