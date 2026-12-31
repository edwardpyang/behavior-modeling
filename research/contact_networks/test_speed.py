import time
import tracemalloc

import numpy as np
import pytest
import speed
from speed import DAYS, KEPT, MEMORY_BUDGET, MODELS, Case, fits, kernel_bytes, main, measure, peak_memory, run_study

from socialsim import Pipeline, Reporting


def test_the_kernel_is_as_large_as_estimated():
    assert kernel_bytes(5, 1) == Pipeline().kernel(5, 5).nbytes
    assert kernel_bytes(5, 7) == Pipeline((Reporting(np.ones((7, 5, 5))),)).kernel(5, 5).nbytes


def test_large_kernels_are_refused_without_making_them():
    tracemalloc.start()
    assert kernel_bytes(100, 1) / 2**20 == pytest.approx(778, abs=1)
    assert kernel_bytes(100, 28) / 2**30 == pytest.approx(21.3, abs=0.05)
    assert fits(80, 1)
    assert not fits(100, 1)
    assert not fits(40, 28)
    assert tracemalloc.get_traced_memory()[1] < 1e6
    tracemalloc.stop()


@pytest.mark.parametrize("by_day", [False, True])
def test_every_model_does_the_same_task(by_day):
    costs = {model: measure(Case(40, 4, model=model, by_day=by_day), 40) for model in MODELS}
    expected = KEPT * Case(40, 4).network().expected().sum()
    for cost in costs.values():
        assert cost.events == pytest.approx(expected, rel=0.1)
        assert 0 < cost.estimate < cost.total
        assert cost.setup > 0
    assert costs["network"].pairs == 780
    assert costs["network"].contacts > 0
    assert np.isnan(costs["habits"].contacts)
    assert 2**24 < peak_memory() < 2**40


def test_a_whole_study_reports_minutes():
    start = time.perf_counter()
    minutes = run_study(Case(20, 4), 40, 1)
    seconds = time.perf_counter() - start
    assert seconds / 10 < 60 * minutes < seconds


def test_command_line_output(capsys, monkeypatch):
    cost = measure(Case(20, 4), 2)
    asked = []
    monkeypatch.setattr(speed, "alone", lambda case, repetitions: asked.append(case) or cost)
    main(["--studies", "0", "0"])
    shown = capsys.readouterr().out
    assert "100 groups, loss differs by day: skipped, kernel 21,792 MiB" in shown
    assert all(2 * kernel_bytes(case.groups, DAYS if case.by_day else 1) <= MEMORY_BUDGET for case in asked)
