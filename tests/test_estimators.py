"""Estimators against an independent implementation (statsmodels)."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.contingency_tables import StratifiedTable

from socialsim import OddsRatio, Scheme, World, conditional_logit, generalized_cmh, mantel_haenszel


def test_mantel_haenszel_matches_statsmodels(sparse):
    keep = (sparse.sum(1) > 0).all(1) & (sparse.sum(2) > 0).all(1)
    ref = StratifiedTable(np.moveaxis(sparse[keep].astype(float), 0, -1))
    est = mantel_haenszel(sparse)
    assert est.log_or == pytest.approx(ref.logodds_pooled)
    assert est.se == pytest.approx(ref.logodds_pooled_se)
    assert est.p == pytest.approx(ref.test_null_odds().pvalue)  # pyrefly: ignore[missing-attribute]


def test_conditional_logit_matches_statsmodels(sparse):
    t = sparse[:60]
    rows = [(s, 1 - row, 1 - col) for (s, row, col), n in np.ndenumerate(t) for _ in range(n)]
    d = pd.DataFrame(rows, columns=["s", "x", "y"])
    ref = ConditionalLogit(d.y, d[["x"]], groups=d.s).fit(disp=0)
    est = conditional_logit(t)
    assert est.log_or == pytest.approx(ref.params.iloc[0], abs=1e-4)
    assert est.se == pytest.approx(ref.bse.iloc[0], rel=1e-3)


def test_generalized_cmh_reduces_to_cmh_for_2x2(sparse):
    g = generalized_cmh(sparse)
    assert g.df == 1
    assert g.p == pytest.approx(mantel_haenszel(sparse).p)


def test_generalized_cmh_is_calibrated():
    r = np.random.default_rng(0)
    row, col = r.dirichlet([3, 2, 1, 1], 80), r.dirichlet([2, 3], 80)
    mu = 12 * np.einsum("si,sj->sij", row, col)
    p = np.array([generalized_cmh(r.poisson(mu)).p for _ in range(2000)])
    assert abs((p < 0.05).mean() - 0.05) < 4 * (0.05 * 0.95 / 2000) ** 0.5


def test_empty_and_one_sided_tables_are_not_estimable():
    for f in (mantel_haenszel, conditional_logit):
        assert np.isnan(f(np.zeros((3, 2, 2))).log_or)
        assert np.isnan(f(np.array([[[5, 0], [3, 4]]])).log_or)


def test_scheme_and_counted_actors_change_the_question(world):
    mu, g = world.expected(), world.groups
    all_actors = OddsRatio("A", "B", versus=("C",))
    subset = OddsRatio("A", "B", versus=("C",), actors_counted=("A", "C"))
    assert all_actors.value(mu, g) == pytest.approx(1.6)
    assert subset.value(mu, g) == pytest.approx(1.6)
    merged = OddsRatio("AC", "B", scheme=Scheme("merged", {"AC": ["A", "C"], "B": ["B"]}))
    assert 1 < merged.value(mu, g) < 1.6


def test_bad_questions_are_rejected(world):
    mu, g = world.expected(), world.groups
    with pytest.raises(ValueError, match="unknown group"):
        OddsRatio("Z", "B", actors_counted=("Z", "A")).value(mu, g)
    with pytest.raises(ValueError, match="two categories"):
        Scheme("bad", {"x": ["A"], "y": ["A", "B"]}).apply(mu, g)


def test_within_merges_strata_before_comparing(world):
    mu, labels = world.expected(), np.array([1, 1, 0, 0, 0, 1])
    merged = np.stack([mu[labels == 0].sum(0), mu[labels == 1].sum(0)])
    question = OddsRatio("A", "B", versus=("C",))
    coarse = OddsRatio("A", "B", versus=("C",), within=labels)
    assert np.allclose(coarse.tables(mu, world.groups), question.tables(merged, world.groups))
    with pytest.raises(ValueError, match="one label per stratum"):
        OddsRatio("A", "B", within=labels[:2]).tables(mu, world.groups)


def test_merging_can_create_a_gap_that_no_stratum_has():
    counts = np.array([[[80.0, 20], [80, 20]], [[2, 18], [18, 162]]])
    world = World.null_from_counts(["yes", "no"], counts, target_groups=["X", "Y"])
    fine, coarse = OddsRatio("yes", "Y"), OddsRatio("yes", "Y", within=np.zeros(2))
    assert fine.value(world.expected(), world.groups) == pytest.approx(1)
    assert abs(np.log(coarse.value(world.expected(), world.groups))) > 0.2


def test_scheme_needs_matching_sides():
    world = World.create(["yes", "no"], [10], [0.5, 0.5], [0.5, 0.5], target_groups=["X", "Y"])
    with pytest.raises(ValueError, match="same groups on both sides"):
        OddsRatio("yes", "yes", scheme=Scheme("s", {"yes": ["yes"], "no": ["no"]})).value(world.expected(), world.groups)
