import json

import numpy as np
import pytest
from death_certificates import (
    BANDS,
    IHS_DEATHS,
    IHS_LABELED,
    PREDICTIVE_VALUE,
    PUBLISHED,
    SENSITIVITY,
    adjusted,
    adjusted_ratio,
    column,
    direction,
    main,
    observations,
    one_year,
    recorded_rates,
    study,
)


def test_figures_were_copied_correctly():
    assert column("weight").sum() == pytest.approx(1, abs=1e-5)
    for name, rate in PUBLISHED.items():
        assert adjusted(column(name)) == pytest.approx(rate, abs=0.3)
    # Corrections are published to two decimals, so allow for their rounding.
    assert np.allclose(column("recorded") * column("correction"), column("corrected"), rtol=0.005)


def test_the_world_has_the_corrected_rates():
    rates = recorded_rates(observations()["no errors"])
    assert rates[:, 0] == pytest.approx(column("corrected"))
    assert rates[:, 1] == pytest.approx(column("white"))
    assert adjusted_ratio(rates) == pytest.approx(1.155, abs=0.001)


def test_errors_by_age_reproduce_every_recorded_rate():
    rates = recorded_rates(observations()["deaths only, by age"])
    assert rates[:, 0] == pytest.approx(column("recorded"), rel=0.005)
    assert adjusted_ratio(rates) == pytest.approx(0.836, abs=0.005)


def test_one_error_rate_gets_the_total_nearly_right_and_ages_wrong():
    rates = recorded_rates(observations()["deaths only, same at every age"])
    assert adjusted_ratio(rates) == pytest.approx(0.82, abs=0.01)
    miss = rates[:, 0] / column("recorded") - 1
    assert miss.min() < -0.15
    assert miss.max() > 0.05


def test_the_same_errors_among_the_living_would_not_reverse_the_comparison():
    rates = recorded_rates(observations()["living and dead alike"], relabel_population=True)
    assert 1 < adjusted_ratio(rates) < 1.155


def test_constant_errors_have_the_published_sensitivity_and_predictive_value():
    truth = one_year().expected()
    kernel = observations()["deaths only, same at every age"].kernel(2, 2)[0]
    right, mistaken = truth[:, 0].sum(0) * kernel[0, [0, 1], 0, 0]
    assert kernel[0, 0, 0, 0] == pytest.approx(SENSITIVITY)
    assert right / (right + mistaken) == pytest.approx(PREDICTIVE_VALUE)
    assert np.allclose(kernel[1, :, 1, :2], np.eye(2))


def test_a_separate_study_also_exceeds_the_tipping_point():
    assert PUBLISHED["white"] / PUBLISHED["recorded"] < IHS_DEATHS / IHS_LABELED


def test_mislabeling_reverses_the_conclusion():
    results = study(200, seed=2).run()
    correct, mislabeled = (direction(estimates) for estimates in results.estimates.values())
    assert correct[1] > 0.7 > 0.01 >= correct[0]
    assert mislabeled[0] > 0.75 > 0.01 >= mislabeled[1]


def test_command_line_output(tmp_path, capsys):
    path = tmp_path / "result.json"
    main(["--repetitions", "3", "--output", str(path)])
    assert len(json.loads(path.read_text())["summary"]) == 2
    assert capsys.readouterr().out.count("\n") > len(BANDS)
