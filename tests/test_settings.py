"""Settings that hold arrays cannot change after they are made, so what is worked out from them stays true."""

import copy
import pickle
from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np
import pytest

from socialsim import (
    ActorLabelError,
    Campaign,
    Course,
    Dates,
    Epidemic,
    MissingLabel,
    Network,
    NetworkCell,
    OddsRatio,
    Outbreak,
    Pipeline,
    Rate,
    Reporting,
    Reports,
    Share,
    SparseNetwork,
    TargetLabelError,
    Tracing,
    World,
)
from socialsim.arrays import own
from socialsim.manifest import describe

PEOPLE = 6
# Every array that is given to the settings below. Nothing may change when these do.
GIVEN = {
    "group": np.array([0, 0, 0, 1, 1, 1]),
    "present": np.ones((3, PEOPLE), bool),
    "table": np.full((2, 2), 0.5),
    "people": np.linspace(0.5, 1, PEOPLE),
    "days": np.ones(3),
    "once": np.ones((1, PEOPLE), bool),
    "pair": np.array([0.5, 0.5]),
    "first": np.array([0, 1]),
}


def make(**given):
    """Return one of each kind of settings, which hold these arrays."""
    network = Network(("a", "b"), given["group"], given["present"], given["table"], activity=given["people"])
    reporting = Reporting(given["table"])
    course = Course(3, 2, 0, 1, 0.5)
    repeated = replace(network, present=np.broadcast_to(given["once"], (3, PEOPLE)))
    return {
        "network": network,
        "repeated attendance": repeated,
        "sparse network": SparseNetwork(("a", "b"), given["group"], given["present"], given["table"], activity=given["people"]),
        "network cell": NetworkCell(network, np.broadcast_to(given["people"], (3, PEOPLE)), Pipeline((reporting,))),
        "epidemic": Epidemic(network, course, given["first"], contacts=given["days"], protection=given["people"], arrivals=given["days"]),
        "campaign": Campaign(network, given["pair"], given["first"], willingness=given["people"], ads=given["days"]),
        "reporting": reporting,
        "reporting in lists": Reporting([[given["pair"]], (given["pair"],)]),
        "cell with lists": NetworkCell(network, np.ones((3, PEOPLE)), Pipeline((Reporting([given["pair"], given["pair"]]),))),
        "actor labels": ActorLabelError(given["table"]),
        "target labels": TargetLabelError(given["table"]),
        "missing labels": MissingLabel(given["table"], given["table"]),
        "world": World.create(("a", "b"), given["days"], given["pair"], given["pair"], given["table"], given["days"]),
        "outbreak": Outbreak.create(("x", "y"), given["pair"], given["pair"], 3),
        "tracing": Tracing(given["pair"], given["pair"]),
        "reports": Reports(given["days"], given["pair"]),
        "dates": Dates(given["pair"]),
        "odds ratio": OddsRatio("a", "b", within=given["days"]),
        "share": Share("a", "b", standard=given["days"]),
        "rate": Rate("a", given["pair"], standard=given["days"]),
    }


SETTINGS = make(**GIVEN)
COPIES = {
    "new": lambda settings: settings,
    "replaced": replace,
    "pickled": lambda settings: pickle.loads(pickle.dumps(settings)),
    "copied": copy.copy,
    "deeply copied": copy.deepcopy,
}


def arrays(value):
    """Return every array in settings, also those in tuples and in other settings."""
    if isinstance(value, np.ndarray):
        return [value]
    if is_dataclass(value):
        value = [getattr(value, item.name) for item in fields(value)]
    return [array for item in value for array in arrays(item)] if isinstance(value, list | tuple) else []


@pytest.mark.parametrize("way", COPIES)
@pytest.mark.parametrize("name", SETTINGS)
def test_arrays_cannot_be_changed(name, way):
    settings = COPIES[way](SETTINGS[name])
    found = arrays(settings)
    assert found
    for array in found:
        # One that repeats values shows the array that holds them.
        for held in (array, array.base):
            if isinstance(held, np.ndarray):
                with pytest.raises(ValueError, match="read-only"):
                    held[...] = 0
    assert describe(settings) == describe(SETTINGS[name])


@pytest.mark.parametrize("name", SETTINGS)
def test_changing_what_was_given_changes_nothing(name):
    given = {name: array.copy() for name, array in GIVEN.items()}
    settings = make(**given)[name]
    for array in given.values():
        array[...] = 0
    assert describe(settings) == describe(SETTINGS[name])


def test_lists_are_kept_as_tuples():
    chances = [[0.5, 1.0], [1.0, 0.5]]
    stage = Reporting(chances)
    before = describe(stage)
    chances[0][0] = 0.0
    assert describe(stage) == before == describe(Reporting([[0.5, 1.0], [1.0, 0.5]]))
    stages: Any = [stage]
    pipeline = Pipeline(stages)
    stages.clear()
    assert pipeline.stages == (stage,)


def test_changed_activity_needs_a_new_network():
    """Expected contacts once came from the old activity, and from the new one after sending the network to a worker."""
    network = replace(SETTINGS["network"], probability=np.full((2, 2), 0.01))
    usual = network.expected().sum()
    assert network.activity is not None
    with pytest.raises(ValueError, match="read-only"):
        network.activity[:] = 20
    active = replace(network, activity=np.full(PEOPLE, 20.0))
    assert network.expected().sum() == usual < active.expected().sum() / 10
    for one in (network, active):
        assert np.array_equal(pickle.loads(pickle.dumps(one)).expected(), one.expected())
    assert describe(network) != describe(active)


def test_an_own_copy_of_repeated_values_stays_small():
    values = np.broadcast_to(np.arange(5.0)[:, None], (5, 1000))
    kept = own(values, int)
    assert kept.dtype == int
    assert np.array_equal(kept, values)
    assert kept.base is not None
    assert kept.base.size == 5
    assert own(3.0).shape == ()


@pytest.mark.parametrize("way", ["pickled", "copied", "deeply copied"])
def test_arrays_in_lists_cannot_make_results_stale(way):
    """What a cell has worked out from its pipeline is sent with it, so the pipeline must stay as it was."""
    cell: Any = COPIES[way](SETTINGS["cell with lists"])
    with pytest.raises(ValueError, match="read-only"):
        cell.pipeline.stages[0].prob[0][:] = 0
    assert np.array_equal(cell.recorded(), SETTINGS["cell with lists"].recorded())


@pytest.mark.parametrize("name", ["network", "sparse network", "world", "reporting"])
def test_settings_of_another_version_are_refused(name):
    settings = SETTINGS[name]
    new = object.__new__(type(settings))
    # Before version 0.6.0 the state was a dictionary.
    for state, sender in ((dict(settings.__dict__), "before 0.6.0"), (("0.0.1", {}), "0.0.1")):
        with pytest.raises(ValueError, match=f"pickled by socialsim {sender}.*make them again"):
            new.__setstate__(state)
