import json

import numpy as np
import pytest
from superspreading import (
    CASES,
    MEAN,
    PAIRS,
    PER_SPREADER,
    PUBLISHED_INTERVAL,
    SPREADERS,
    ask,
    dispersion_by_setting,
    household_first,
    lone_cases,
    main,
    mean_by_setting,
    outbreaks,
    share_of_large_clusters,
    study,
    tipping_point,
)

from socialsim import Tracing

WORLDS = outbreaks()
MEASURED = WORLDS["social settings differ"]


def test_the_figures_agree_with_each_other():
    assert PAIRS.sum() == 171
    assert CASES == 295
    # Some cases infected people in both settings, so the two groups of spreaders overlap.
    spreaders = PAIRS / PER_SPREADER
    assert max(spreaders) < SPREADERS < spreaders.sum()


def test_dispersions_give_the_published_averages_in_simulated_cases():
    infected = MEASURED.sample(400_000, np.random.default_rng(1))
    for place, per_spreader in enumerate(PER_SPREADER):
        counts = infected[:, place]
        assert counts[counts > 0].mean() == pytest.approx(per_spreader, rel=0.03)
    assert infected.mean(0) == pytest.approx(mean_by_setting(), rel=0.05)


def test_the_overall_figures_were_not_fitted_and_agree():
    assert PUBLISHED_INTERVAL[0] < ask(MEASURED)["dispersion"] < PUBLISHED_INTERVAL[1]
    assert MEASURED.distribution()[0] == pytest.approx(1 - SPREADERS / CASES, abs=0.03)


def test_rounding_in_the_source_does_not_matter(monkeypatch):
    for shift in (-0.005, 0.005):
        monkeypatch.setattr("superspreading.PER_SPREADER", PER_SPREADER + shift)
        size = dispersion_by_setting()
        assert size[0] == pytest.approx(1.23, abs=0.06)
        assert size[1] == pytest.approx(0.037, abs=0.001)


def test_the_three_worlds_look_alike_when_tracing_is_complete():
    found = [ask(world) for world in WORLDS.values()]
    for one in found:
        assert one["mean"] == pytest.approx(MEAN, rel=1e-5)
        assert one["dispersion"] == pytest.approx(found[0]["dispersion"], rel=1e-4)
        assert one["80% from"] == pytest.approx(0.21, abs=0.01)


def test_household_first_tracing_moves_dispersion_in_three_directions():
    before, after = ({name: ask(world, household_first(share))["dispersion"] for name, world in WORLDS.items()} for share in (1, 0.25))
    assert after["social settings differ"] > 1
    assert after["people differ"] == pytest.approx(before["people differ"], rel=1e-4)
    assert after["both settings alike"] < 0.75 * before["both settings alike"]


def test_missing_lone_cases_hides_superspreading_in_every_world():
    for world in WORLDS.values():
        assert ask(world, lone_cases(0.5))["dispersion"] > 1


def test_tipping_points_give_a_dispersion_of_one():
    for make in (household_first, lone_cases):
        assert ask(MEASURED, make(tipping_point(make, MEASURED)))["dispersion"] == pytest.approx(1)


def test_missed_links_break_up_large_clusters():
    shares = [share_of_large_clusters(MEASURED, household_first(share)) for share in (1, 0.5, 0.25)]
    assert shares == sorted(shares, reverse=True)
    assert shares[0] > 3 * shares[2]


def test_simulated_studies_of_hong_kong_s_size():
    rows = {(row.cell, row.analysis): row for row in study(400, seed=2).run().summary()}
    # The usual method assumes one negative binomial. The sum of two very different ones is something else.
    assert rows["social settings differ, complete", "dispersion"].coverage < 0.92
    assert rows["people differ, complete", "dispersion"].coverage > 0.92
    assert rows["social settings differ, half of lone cases", "dispersion"].coverage < 0.4


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    saved = json.loads(path.read_text())
    assert len(saved["summary"]) == 21
    assert ask(MEASURED, Tracing(0.5))["mean"] == pytest.approx(MEAN / 2, rel=1e-5)
    assert "published 0.45" in capsys.readouterr().out
