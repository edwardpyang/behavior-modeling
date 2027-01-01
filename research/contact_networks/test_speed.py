import time
import tracemalloc

import numpy as np
import pytest
import speed
from speed import (
    ATTENDANCE,
    DAYS,
    KEPT,
    MEMORY_BUDGET,
    MODELS,
    Case,
    compare,
    fits,
    kernel_bytes,
    main,
    measure,
    peak_memory,
    per_person,
    run_study,
    time_draw,
)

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
    monkeypatch.setattr(speed, "alone", lambda work, case, repetitions: asked.append(case) or cost)
    main(["--studies", "0", "0"])
    shown = capsys.readouterr().out
    assert "100 groups, loss differs by day: skipped, kernel 21,792 MiB" in shown
    assert all(2 * kernel_bytes(case.groups, DAYS if case.by_day else 1) <= MEMORY_BUDGET for case in asked)


def test_uneven_networks_are_those_of_the_plan():
    usual, uneven, dominated = (per_person(400, 11, **changes).network() for changes in ({}, {"uneven": True}, {"dominated": True}))
    assert 2 * usual.expected().sum() / 400 / DAYS == pytest.approx(11, abs=0.1)
    assert usual.activity is None
    assert usual.present.all()
    assert uneven.present.mean() == pytest.approx(ATTENDANCE, abs=0.02)
    assert uneven.activity is not None
    # A gamma distribution with this shape and scale has a mean of 1 and a variance of 2.
    assert uneven.activity.mean() == pytest.approx(1, abs=0.25)
    assert uneven.activity.var() == pytest.approx(2, rel=0.6)
    assert dominated.activity is not None
    assert dominated.activity.max() == dominated.activity.sum() / 2 == 200


def test_both_kinds_of_network_are_timed_on_the_same_contacts(monkeypatch):
    monkeypatch.setattr(speed, "RELEASE_WORKERS", 1)
    assert np.all(compare(Case(20, 4), 2) > 0)
    for changes in ({}, {"uneven": True}, {"dominated": True}):
        found = [time_draw(Case(40, 4, model=model, **changes), 20)[1] for model in speed.NETWORKS]
        assert found[0] == pytest.approx(found[1], rel=0.1)


def test_command_line_comparison(capsys, monkeypatch):
    asked = []
    monkeypatch.setattr(speed, "compare", lambda case, pairs: np.tile([case.people, 1.0], (pairs, 1)))
    monkeypatch.setattr(speed, "alone", lambda work, case, repetitions: asked.append(case) or (1.0, 11.0, 2**30))
    main(["--sparse", "3"])
    shown = capsys.readouterr().out
    assert shown.count("2000.00") == 6 + 2
    assert {case.model for case in asked} == set(speed.NETWORKS)
    assert not any(case.model == "network" and case.people == speed.HUGE for case in asked)
