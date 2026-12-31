import numpy as np
import pytest
import statsmodels.api as sm

from socialsim import DailyGrowth, EarlyInfections, Groups, GrowthFit, InfectionsFit, Scale
from socialsim.growth import early_growth

GROUPS = Groups(("cases by day",), tuple(map(str, range(30))))


@pytest.mark.parametrize("seed", range(4))
def test_growth_fit_matches_statsmodels(seed):
    generator = np.random.default_rng(seed)
    days = np.arange(21)
    counts = generator.negative_binomial(2, 2 / (2 + 8 * np.exp(0.1 * days * (-1) ** seed))).astype(float)
    counts[0] += 10
    found = GrowthFit(start=1)(counts)
    model = sm.GLM(counts, sm.add_constant(days), family=sm.families.Poisson()).fit(scale="X2")
    assert model.scale > 1
    assert found.point == pytest.approx(model.params[1], abs=1e-7)
    assert found.se == pytest.approx(model.bse[1], rel=1e-5)
    assert found.p == pytest.approx(model.pvalues[1], rel=1e-4)


def test_counts_that_vary_too_little_do_not_shrink_the_error():
    days = np.arange(21)
    counts = np.rint(5 * np.exp(0.1 * days))
    model = sm.GLM(counts, sm.add_constant(days), family=sm.families.Poisson()).fit()
    assert model.pearson_chi2 < model.df_resid
    assert GrowthFit(start=1)(counts).se == pytest.approx(model.bse[1], rel=1e-5)


def test_growth_fit_reads_exact_growth():
    counts = 3 * np.exp(0.12 * np.arange(30))
    found = GrowthFit()(counts)
    assert found.point == pytest.approx(0.12)
    assert found.value == pytest.approx(np.exp(0.12))
    assert found.scale is Scale.LOG
    assert GrowthFit()(counts[::-1]).point == pytest.approx(-0.12)


def test_windows_by_hand():
    counts = np.array([0, 2, 0, 5, 4, 6, 9, np.nan, np.nan])

    def window(**changes):
        used = GrowthFit(**changes).window(counts)
        return None if used is None else used.tolist()

    assert window(start=7, days=3) == [5, 4, 6]
    assert window(start=7, days=5) is None
    assert window(start=7, days=3, latest=True) == [4, 6, 9]
    assert window(start=27, days=3, latest=True) is None
    assert window(start=7, days=8, latest=True) is None


@pytest.mark.parametrize("day", [0, 3, 12])
def test_a_missing_day_is_refused_and_not_skipped(day):
    counts = 5 * np.exp(0.1 * np.arange(30))
    counts[day] = np.nan
    for fit in (GrowthFit(), GrowthFit(days=7, latest=True)):
        with pytest.raises(ValueError, match="missing"):
            fit(counts)
    # Days that are not known yet come at the end, and are no gap.
    counts[day] = 5 * np.exp(0.1 * day)
    counts[25:] = np.nan
    assert GrowthFit(days=10)(counts).point == pytest.approx(0.1)


@pytest.mark.parametrize("counts", [np.zeros(30), np.r_[12, np.zeros(29)], np.full(30, np.nan), np.r_[np.full(5, 4.0), np.full(25, np.nan)]])
def test_too_little_data_has_no_estimate(counts):
    assert np.isnan(GrowthFit()(counts).point)
    assert np.isnan(InfectionsFit((1.0,))(counts).point)


def test_infections_from_growth_by_hand():
    counts = 3 * np.exp(0.1 * np.arange(30))
    # If infections always follow after five days, cases multiply by exp(0.5) from one to the next.
    found = InfectionsFit((0, 0, 0, 0, 1))(counts)
    assert found.value == pytest.approx(np.exp(0.5))
    assert found.se == pytest.approx(5 * GrowthFit()(counts).se)
    mixed = InfectionsFit((0, 0.5, 0, 0.5))(counts)
    assert mixed.value == pytest.approx(1 / (0.5 * np.exp(-0.2) + 0.5 * np.exp(-0.4)))


def test_error_of_infections_follows_growth():
    interval, step = (0.1, 0.2, 0.3, 0.4), 1e-5
    days = np.arange(30)
    low, high = (InfectionsFit(interval)(5 * np.exp((0.1 + move) * days)).point for move in (-step, step))
    fit = InfectionsFit(interval)(5 * np.exp(0.1 * days))
    assert fit.se / GrowthFit()(5 * np.exp(0.1 * days)).se == pytest.approx((high - low) / (2 * step), rel=1e-4)


def test_true_growth_by_hand():
    # Two people infected after three days, half of them before symptoms: cases double every three days.
    early = np.zeros((2, 5))
    early[:, 2] = 1
    assert early_growth(early) == pytest.approx(np.log(2) / 3)
    assert DailyGrowth().value(early, GROUPS) == pytest.approx(2 ** (1 / 3))
    assert EarlyInfections().value(early, GROUPS) == 2
    assert early_growth(early / 4) == pytest.approx(np.log(0.5) / 3)
    assert np.isnan(early_growth(np.zeros((2, 5))))


def test_the_same_growth_can_come_from_different_infections_per_case():
    """Daily counts alone cannot tell these two outbreaks apart."""
    quick, slow = np.zeros((2, 8)), np.zeros((2, 8))
    quick[0, 2], slow[0, 6] = np.exp(0.1 * 3), np.exp(0.1 * 7)
    assert early_growth(quick) == pytest.approx(early_growth(slow))
    assert EarlyInfections().value(slow, GROUPS) / EarlyInfections().value(quick, GROUPS) == pytest.approx(np.exp(0.4))


def test_misuse_is_refused():
    with pytest.raises(TypeError, match="InfectionsFit"):
        _ = EarlyInfections().estimator
    with pytest.raises(TypeError, match="method"):
        DailyGrowth().value(np.ones(30), GROUPS)
    with pytest.raises(TypeError, match="EpidemicCell"):
        DailyGrowth().tables(np.ones(30), Groups(("a",), ("b",)))
    for start, days in ((0, 21), (10, 2)):
        with pytest.raises(ValueError):
            GrowthFit(start, days)
    for interval in ((0.5,), (), (-1, 2)):
        with pytest.raises(ValueError):
            InfectionsFit(interval)
