"""Published data whose answer is well known."""

import numpy as np
import pytest

from socialsim import Groups, OddsRatio, conditional_logit, mantel_haenszel

# Applicants to the six largest graduate departments at Berkeley, fall 1973: men admitted and rejected, then
# women. Bickel, Hammel and O'Connell (1975), Science 187, 398-404, as published in R's UCBAdmissions.
BERKELEY = {
    "A": (512, 313, 89, 19),
    "B": (353, 207, 17, 8),
    "C": (120, 205, 202, 391),
    "D": (138, 279, 131, 244),
    "E": (53, 138, 94, 299),
    "F": (22, 351, 24, 317),
}


def test_berkeley_gap_disappears_within_departments():
    counts = np.array([[[men_in, women_in], [men_out, women_out]] for men_in, men_out, women_in, women_out in BERKELEY.values()], float)
    assert counts.sum() == 4526
    assert counts[:, 0].sum(0) / counts.sum((0, 1)) == pytest.approx([0.445, 0.304], abs=5e-4)
    sides = Groups(("admitted", "rejected"), ("men", "women"))

    pooled = mantel_haenszel(OddsRatio("admitted", "women", within=np.zeros(6)).tables(counts, sides))
    assert pooled.odds_ratio == pytest.approx((557 / 1278) / (1198 / 1493))
    assert pooled.p < 0.001

    for estimator in (mantel_haenszel, conditional_logit):
        within = estimator(OddsRatio("admitted", "women").tables(counts, sides))
        assert within.odds_ratio == pytest.approx(1.10, abs=0.01)
        assert within.p > 0.2
