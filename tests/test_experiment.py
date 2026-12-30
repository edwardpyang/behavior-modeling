import json

import numpy as np

from observation_support import ASK, full_pipeline
from socialsim import AgentEngine, Analysis, Cell, Experiment, conditional_logit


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
