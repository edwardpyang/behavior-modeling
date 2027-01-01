import hashlib
import json
import tracemalloc

import numpy as np
import pytest

from observation_support import ASK, full_pipeline
from socialsim import (
    ActorLabelError,
    AgentEngine,
    Analysis,
    Cell,
    Dispersion,
    Experiment,
    OddsRatio,
    Outbreak,
    OutbreakCell,
    Pipeline,
    Rate,
    Share,
    conditional_logit,
    mantel_haenszel,
)
from socialsim.manifest import describe


def make(world, cells=("a", "b"), seed=9):
    pipe = full_pipeline()
    options = {"a": Cell(world, pipe), "b": Cell(world, pipe, AgentEngine(50, 0.5, 0.5))}
    return Experiment(
        {c: options[c] for c in cells},
        {"mh": Analysis(ASK), "clogit": Analysis(ASK, conditional_logit)},
        repetitions=40,
        seed=seed,
    )


def same(x, y):
    return all(np.array_equal(x.estimates[k], y.estimates[k], equal_nan=True) for k in y.estimates)


def test_results_do_not_depend_on_worker_count(world):
    one = make(world).run(workers=1)
    assert same(one, make(world).run(workers=2))
    assert same(one, make(world).run(workers=3))


def test_adding_a_cell_leaves_the_others_unchanged(world):
    assert same(make(world).run(), make(world, cells=("b",)).run())


def test_seed_and_common_random_numbers(world):
    assert not same(make(world).run(), make(world, seed=10).run())
    crn = Experiment({"x": Cell(world), "y": Cell(world)}, {"mh": Analysis(ASK)}, 10, common_random_numbers=True).run()
    assert np.array_equal(crn.estimates["x", "mh"], crn.estimates["y", "mh"])


def test_recovers_truth_when_observation_is_perfect(world):
    s = Experiment({"clean": Cell(world)}, {"mh": Analysis(ASK)}, 2000, seed=1).run().summary()[0]
    assert abs(s.bias) < 0.02
    assert 0.935 < s.coverage < 0.965


def test_manifest_is_json_and_identifies_the_configuration(world):
    m = make(world).manifest()
    json.dumps(m)
    assert m["config_sha256"] == make(world).manifest()["config_sha256"]
    other = make(world.with_odds_ratio("A", "B", 1.01)).manifest()
    assert m["config_sha256"] != other["config_sha256"]


def test_an_odds_ratio_with_no_true_value_has_no_bias_or_coverage(world):
    # A and C never have an event, but wrong labels record some.
    mislabeled = Pipeline((ActorLabelError(np.array([[0.9, 0.1, 0], [0.1, 0.9, 0], [0, 0, 1]])),))
    cell = Cell(world.with_odds_ratio("A", "C", 0), mislabeled)
    results = Experiment(
        {"x": cell}, {"usual": Analysis(OddsRatio("A", "B", versus=("A",))), "zero": Analysis(OddsRatio("A", "C", versus=("B",)))}, 50
    ).run()
    usual, zero = results.summary()
    assert np.isfinite([usual.bias, usual.coverage]).all()
    assert np.isnan(zero.truth)
    assert np.isfinite(zero.recorded)
    assert np.isnan([zero.bias, zero.bias_mcse, zero.coverage]).all()
    assert zero.rejection == 1  # A test against no association still ran.
    assert zero.failed == zero.no_error == zero.no_p == 0
    line = results.table().splitlines()[2]
    assert "undefined" in line
    assert "nan" not in line
    assert line.split()[-5:-2] == ["-", "-", "100.0%"]


def test_a_truth_at_the_end_of_the_scale_has_no_bias_or_coverage(world):
    # Counts that vary by chance only have infinite dispersion, and a share of 0 has an infinite logit.
    outbreak = OutbreakCell(Outbreak.create(["home"], 0.8, np.inf, cases=200))
    endless = Experiment({"x": outbreak}, {"k": Analysis(Dispersion())}, 60).run().summary()[0]
    assert endless.truth == np.inf
    assert 0 < endless.failed < 60
    assert np.isnan([endless.bias, endless.coverage]).all()
    mislabeled = Pipeline((ActorLabelError(np.array([[1, 0, 0], [0.1, 0.9, 0], [0, 0, 1]])),))
    never = Experiment({"x": Cell(world.with_odds_ratio("A", "C", 0), mislabeled)}, {"share": Analysis(Share("A", "C"))}, 20).run().summary()[0]
    assert never.truth == 0
    assert never.failed == 0
    assert np.isnan([never.bias, never.coverage]).all()


def missing_parts(tables):
    """Return an estimate that sometimes lacks a point, an error or a p-value, by the last digit of the first count."""
    point, error, p = mantel_haenszel(tables)
    kind = int(tables[0, 0, 0]) % 4
    return (np.nan if kind == 0 else point), (error if kind > 1 else np.inf), (p if kind != 2 else np.nan)


def test_missing_estimates_errors_and_p_values_are_counted_apart(world):
    results = Experiment({"x": Cell(world)}, {"all": Analysis(ASK), "some": Analysis(ASK, missing_parts)}, 200).run()
    whole, some = results.summary()
    assert (whole.failed, whole.no_error, whole.no_p) == (0, 0, 0)
    estimates, full = results.estimates["x", "some"], results.estimates["x", "all"]
    found = [np.isfinite(estimates[:, part]) for part in range(3)]
    assert some.failed == (~found[0]).sum() > 0
    assert some.no_error == (found[0] & ~found[1]).sum() > 0
    assert some.no_p == (found[0] & ~found[2]).sum() > 0
    # Each column uses every repetition that has what it needs.
    error = full[:, 0] - np.log(1.6)
    assert some.bias == pytest.approx(error[found[0]].mean())
    assert some.coverage == pytest.approx((np.abs(error) <= 1.959964 * full[:, 1])[found[0] & found[1]].mean())
    assert some.rejection == pytest.approx((full[:, 2] < 0.05)[found[0] & found[2]].mean())
    assert results.table().splitlines()[2].endswith(f"{some.failed} (+{some.no_error} no error, {some.no_p} no p)")


def test_a_measure_without_a_test_is_not_a_failure(world):
    people = np.full((6, 3), 9_000.0)
    results = Experiment({"x": Cell(world)}, {"share": Analysis(Share("A", "B")), "rate": Analysis(Rate("B", people))}, 20).run()
    for row, line in zip(results.summary(), results.table().splitlines()[1:], strict=True):
        assert np.isnan(row.rejection)
        assert (row.failed, row.no_error, row.no_p) == (0, 0, 0)
        assert line.endswith("  0")


@pytest.mark.parametrize(
    "array",
    [
        np.random.default_rng(1).random((300, 500)),
        np.random.default_rng(1).random((300, 500)).T,
        np.random.default_rng(1).random((300, 500))[::-2, ::3],
        np.broadcast_to(np.random.default_rng(1).random((1, 500)) < 0.5, (300, 500)),
        np.broadcast_to(np.arange(300)[:, None, None], (300, 7, 50)),
        np.array(["a", "longer"] * 50),
    ],
    ids=["rows first", "columns first", "parts", "repeated", "repeated twice", "text"],
)
def test_a_checksum_is_that_of_the_written_out_array(array):
    assert describe(array)["sha256"] == hashlib.sha256(array.tobytes()).hexdigest()


def test_a_checksum_does_not_write_out_repeated_values():
    attendance = np.broadcast_to(np.ones((1, 100_000), bool), (200, 100_000))
    tracemalloc.start()
    describe(attendance)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1e6
