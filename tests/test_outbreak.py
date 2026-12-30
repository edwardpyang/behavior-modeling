import numpy as np
import pytest
from scipy import stats
from scipy.special import gammaln

from socialsim import Analysis, Cell, ChainCell, Experiment, Outbreak, OutbreakCell, Reproduction, Share, Tracing
from socialsim.outbreak import chain_sizes

R, K = 0.58, 0.43


def negative_binomial(mean, dispersion, size=400):
    return stats.nbinom.pmf(np.arange(size), dispersion, dispersion / (dispersion + mean))


def moments(chance):
    number = np.arange(len(chance))
    mean = chance @ number
    return mean, chance @ (number - mean) ** 2


def test_one_setting_is_negative_binomial():
    chance = Outbreak.create(["all"], 3.0, 0.4, 1).distribution()
    assert chance == pytest.approx(negative_binomial(3, 0.4, len(chance)), abs=1e-12)
    assert Outbreak.create(["all"], 3.0, np.inf, 1).distribution()[:40] == pytest.approx(stats.poisson.pmf(np.arange(40), 3), abs=1e-12)


def test_losing_links_matches_a_binomial_matrix():
    outbreak = Outbreak.create(["home", "work"], [0.8, 1.5], [1.2, 0.3], 1)
    size = 400
    number = np.arange(size)
    parts = []
    for mean, dispersion, traced in ((0.8, 1.2, 0.9), (1.5, 0.3, 0.25)):
        lost = stats.binom.pmf(number[:, None], number[None], traced)
        parts.append(lost @ negative_binomial(mean, dispersion))
    expected = np.convolve(*parts)[:size]
    found = outbreak.distribution([0.9, 0.25])
    assert found[:64] == pytest.approx(expected[:64], abs=1e-10)


def test_a_person_factor_with_no_other_unevenness_is_negative_binomial_at_any_tracing():
    outbreak = Outbreak.create(["home", "work"], [1.0, 3.0], np.inf, 1, person=0.45)
    assert outbreak.distribution()[:200] == pytest.approx(negative_binomial(4, 0.45, 200), abs=1e-9)
    # Unevenness that belongs to the person does not depend on which settings are traced.
    assert outbreak.distribution([1, 0.25])[:100] == pytest.approx(negative_binomial(1.75, 0.45, 100), abs=1e-9)


def test_variance_of_a_mixture_matches_the_formula():
    mean, dispersion, person = np.array([0.7, 1.4]), np.array([2.0, 0.5]), 0.8
    found, variance = moments(Outbreak.create(["home", "work"], mean, dispersion, 1, person=person).distribution())
    within = mean + mean**2 * (1 + 1 / person) / dispersion
    assert found == pytest.approx(mean.sum(), rel=1e-6)
    assert variance == pytest.approx(within.sum() + mean.sum() ** 2 / person, rel=1e-5)


def test_a_household_can_run_out_of_people():
    capped = Outbreak.create(["home"], 2.0, 0.5, 1, most=3)
    full = negative_binomial(2, 0.5)
    assert capped.distribution()[:4] == pytest.approx([*full[:3], 1 - full[:3].sum()])
    assert capped.distribution()[4:].max() < 1e-15
    thinned = capped.distribution(0.5)
    assert thinned[3] == pytest.approx(capped.distribution()[3] / 8)
    assert moments(thinned)[0] == pytest.approx(moments(capped.distribution())[0] / 2)


@pytest.mark.parametrize(
    ("outbreak", "tracing"),
    [
        (Outbreak.create(["home", "work"], [0.4, 0.5], [1.0, 0.2], 400), Tracing([0.9, 0.4], [0.5, 0.8, 1])),
        (Outbreak.create(["home", "work"], [0.4, 0.5], [np.inf, 0.6], 400, person=0.7, most=[3, np.inf]), Tracing([0.9, 0.4])),
    ],
)
@pytest.mark.parametrize("kind", [OutbreakCell, ChainCell])
def test_draws_match_what_is_expected(outbreak, tracing, kind):
    generator = np.random.default_rng(5)
    cell = kind(outbreak, tracing)
    draws = np.zeros((800, 12))
    for row in draws:
        found = cell.draw(generator)[:12]
        row[: len(found)] = found
    error = draws.std(0, ddof=1) / len(draws) ** 0.5
    expected = cell.recorded()[:12]
    assert np.all(np.abs(draws.mean(0) - expected) < 4.5 * error + 1e-3)
    assert expected.sum() < cell.truth().sum() or kind is ChainCell


def test_chain_sizes_match_the_published_formula():
    size = np.arange(1, 60)
    # Blumberg and Lloyd-Smith (2013), PLOS Computational Biology 9(5), for a negative binomial.
    log = gammaln(K * size + size - 1) - gammaln(K * size) - gammaln(size + 1)
    published = np.exp(log + (size - 1) * np.log(R / K) - (K * size + size - 1) * np.log1p(R / K))
    found = chain_sizes(negative_binomial(R, K))
    assert found[1:60] == pytest.approx(published, abs=1e-12)
    assert found @ np.arange(len(found)) == pytest.approx(1 / (1 - R), rel=1e-5)


def test_chain_sizes_match_the_borel_distribution_when_infections_are_poisson():
    size = np.arange(1, 30)
    borel = np.exp(-0.5 * size + (size - 1) * np.log(0.5 * size) - gammaln(size + 1))
    assert chain_sizes(stats.poisson.pmf(np.arange(60), 0.5))[1:30] == pytest.approx(borel, abs=1e-12)


def test_missed_links_split_chains_and_keep_every_case():
    outbreak = Outbreak.create(["home", "work"], [0.3, 0.28], [1.0, 0.2], 100)
    whole, split = (ChainCell(outbreak, tracing).recorded() for tracing in (Tracing(), Tracing([1, 0.25])))
    assert whole.sum() == pytest.approx(100)
    assert split.sum() > whole.sum()
    assert split @ np.arange(len(split)) == pytest.approx(whole @ np.arange(len(whole)), rel=1e-5)


def test_endless_chains_and_bad_inputs_are_refused():
    growing = ChainCell(Outbreak.create(["all"], 1.2, 0.5, 10))
    for run in (growing.truth, lambda: growing.draw(np.random.default_rng(0))):
        with pytest.raises(ValueError, match="may never end"):
            run()
    with pytest.raises(ValueError, match="unique names"):
        Outbreak.create(["a", "a"], 1, 1, 10)
    with pytest.raises(ValueError, match="positive"):
        Outbreak.create(["a"], 1, 0, 10)
    with pytest.raises(ValueError, match="mean must be"):
        Outbreak.create(["a"], -1, 1, 10)
    with pytest.raises(ValueError, match="one for each of 1"):
        Outbreak.create(["a"], 1, 1, 10).distribution([1, 1])
    with pytest.raises(ValueError, match="between 0 and 1"):
        Outbreak.create(["a"], 1, 1, 10).distribution(1.5)
    with pytest.raises(ValueError, match="not all 0"):
        Tracing(cases=0).kept(3)


def test_long_chains_near_one_infection_each():
    outbreak = Outbreak.create(["home", "work"], [0.4, 0.5], [1.0, 0.2], 1)
    chains = ChainCell(outbreak).truth()
    assert chains.sum() == pytest.approx(1)
    assert chains @ np.arange(len(chains)) == pytest.approx(10, rel=1e-4)


def test_questions_about_groups_refuse_infections():
    cell = OutbreakCell(Outbreak.create(["a", "b"], 0.4, 1, 50))
    with pytest.raises(TypeError, match="from a Cell"):
        Share("infections per case", "a").value(cell.truth(), cell.groups)


def test_questions_about_infections_refuse_groups(world):
    with pytest.raises(TypeError, match="OutbreakCell"):
        Experiment({"x": Cell(world)}, {"q": Analysis(Reproduction())}, 2).run()
