import json
import warnings

import numpy as np
import pytest
import statsmodels.api as sm

from socialsim import Analysis, ChainCell, ClusterReproduction, Dispersion, Experiment, Outbreak, OutbreakCell, Reproduction, TopShare, Tracing
from socialsim.spread import cluster_mean_infections, dispersion, fit_negative_binomial, fitted_top_share, mean_infections, top_share

# Hong Kong, January to April 2020: Adam et al. (2020), Nature Medicine 26, 1714-1719.
HONG_KONG = Outbreak.create(["all"], 0.58, 0.43, 291)
ASKED = {"mean": Reproduction(), "dispersion": Dispersion(), "80%": TopShare()}


def value(question, cell):
    return question.value(cell.recorded(), cell.groups)


def test_fit_matches_statsmodels():
    counts = np.random.default_rng(3).negative_binomial(0.6, 0.6 / (0.6 + 1.3), 800)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.NegativeBinomial(counts, np.ones(len(counts))).fit(disp=False, method="newton", start_params=[0.2, 1.5], maxiter=200)
    found = fit_negative_binomial(np.bincount(counts))
    assert np.log(found.mean) == pytest.approx(model.params[0], abs=1e-6)
    assert 1 / found.dispersion == pytest.approx(model.params[1], rel=1e-5)
    assert found.mean_se == pytest.approx(model.bse[0], rel=1e-4)
    # The package fits 1 / dispersion, whose relative error is the error of either logarithm.
    assert found.dispersion_se == pytest.approx(model.bse[1] / model.params[1], rel=1e-3)


def test_hong_kong_gives_the_published_share_of_cases():
    truth = value(TopShare(), OutbreakCell(HONG_KONG))
    assert truth == pytest.approx(0.19, abs=0.005)
    assert value(Dispersion(), OutbreakCell(HONG_KONG)) == pytest.approx(0.43, rel=1e-6)
    assert value(Reproduction(), OutbreakCell(HONG_KONG)) == pytest.approx(0.58, rel=1e-6)


def test_top_share_by_hand():
    # Ten cases: one infects 6, two infect 2 each, seven infect nobody.
    cases = np.array([7, 0, 2, 0, 0, 0, 1])
    assert top_share(cases, 0.6) == pytest.approx(0.1)
    assert top_share(cases, 0.8) == pytest.approx(0.2)
    assert top_share(cases, 1 - 1e-12) == pytest.approx(0.3)


def test_random_loss_of_links_changes_the_mean_and_not_the_dispersion():
    for links in (0.5, 0.1):
        cell = OutbreakCell(HONG_KONG, Tracing(links))
        assert value(Reproduction(), cell) == pytest.approx(0.58 * links, rel=1e-5)
        assert value(Dispersion(), cell) == pytest.approx(0.43, rel=1e-4)


def test_losing_cases_that_infected_nobody_hides_unevenness():
    cell = OutbreakCell(HONG_KONG, Tracing(cases=[0.4, 1]))
    nobody = (1 + 0.58 / 0.43) ** -0.43
    assert value(Reproduction(), cell) == pytest.approx(0.58 / (1 - 0.6 * nobody), rel=1e-5)
    assert value(Dispersion(), cell) > 1


def test_clusters_show_the_mean_that_links_leave():
    outbreak = Outbreak.create(["home", "work"], [0.3, 0.28], [1.0, 0.2], 200)
    assert ClusterReproduction().value(ChainCell(outbreak).truth(), ChainCell(outbreak).groups) == pytest.approx(0.58, rel=1e-5)
    assert value(ClusterReproduction(), ChainCell(outbreak, Tracing([1, 0.25]))) == pytest.approx(0.3 + 0.07, rel=1e-5)
    # If half of all cases are missed, half the infections of a recorded case are too.
    assert value(ClusterReproduction(), ChainCell(outbreak, Tracing(cases=0.5))) == pytest.approx(0.29, rel=1e-5)


def test_estimates_are_right_when_tracing_is_complete():
    outbreak = Outbreak.create(["all"], 0.58, 0.43, 2000)
    results = Experiment({"complete": OutbreakCell(outbreak)}, {name: Analysis(question) for name, question in ASKED.items()}, 1000, seed=2).run()
    for row in results.summary():
        assert 0.93 < row.coverage < 0.97, row
        assert abs(row.bias) < 0.02, row
        assert row.failed == 0
    chains = Experiment({"complete": ChainCell(outbreak)}, {"clusters": Analysis(ClusterReproduction())}, 1000, seed=2).run().summary()[0]
    assert 0.92 < chains.coverage < 0.97


def test_no_estimate_without_enough_spread():
    steady = np.array([10, 30, 10])
    assert fit_negative_binomial(steady).dispersion == np.inf
    assert np.isnan(dispersion(steady).point)
    assert np.isnan(fitted_top_share((steady, 0.8)).point)
    assert np.isfinite(mean_infections(steady).point)
    for estimator in (mean_infections, dispersion):
        assert np.isnan(estimator(np.array([12])).point)
    assert np.isnan(cluster_mean_infections(np.array([0, 9])).point)


def test_the_mean_is_tested_against_one():
    cases = np.random.default_rng(1).negative_binomial(1, 1 / 3, 400)
    found = mean_infections(np.bincount(cases))
    assert found.p < 0.001
    assert found.interval()[0] > 1


def test_workers_and_manifest():
    cells = {"cases": OutbreakCell(HONG_KONG, Tracing(0.8))}
    runs = [Experiment(cells, {"k": Analysis(Dispersion())}, 20, seed=3) for _ in range(2)]
    one, two = runs[0].run(1), runs[1].run(2)
    assert np.array_equal(one.estimates["cases", "k"], two.estimates["cases", "k"], equal_nan=True)
    text = json.dumps(one.manifest, allow_nan=False)
    assert "socialsim.spread.dispersion" in text


def test_a_question_about_cases_refuses_clusters():
    with pytest.raises(TypeError, match="OutbreakCell"):
        value(Dispersion(), ChainCell(HONG_KONG))
    with pytest.raises(TypeError, match="ChainCell"):
        value(ClusterReproduction(), OutbreakCell(HONG_KONG))
    with pytest.raises(ValueError, match="between 0 and 1"):
        TopShare(1.0)
