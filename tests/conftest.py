import numpy as np
import pytest

from socialsim import World


@pytest.fixture
def world():
    """Six strata in two zones, three groups, uneven exposure, one real association."""
    r = np.random.default_rng(7)
    return World.create(
        ["A", "B", "C"],
        intensity=[400, 300, 500, 250, 350, 450],
        actors=r.dirichlet([4, 3, 2], 6),
        targets=r.dirichlet([3, 3, 2], 6),
        zones=[0, 0, 0, 1, 1, 1],
    ).with_odds_ratio("A", "B", 1.6)


@pytest.fixture
def sparse():
    """200 random 2x2 tables, many of them small."""
    r = np.random.default_rng(3)
    return r.poisson(r.gamma(1.0, [[3, 2], [4, 5]], size=(200, 2, 2)))
