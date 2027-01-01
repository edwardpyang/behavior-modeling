"""Time and weigh network simulations against the budget in the plan, beside the engines that know less.

With ``--sparse`` it repeats the comparison of ``SparseNetwork`` with ``Network`` in docs/plans/sparse-networks-plan.md.

Networks here are made up. Each case runs in a process of its own, so that its peak memory is its own.
"""

import argparse
import os
import platform
import resource
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from importlib.metadata import version
from multiprocessing import get_context
from typing import Any, NamedTuple

import numpy as np

from socialsim import (
    AgentEngine,
    AggregateEngine,
    Analysis,
    Cell,
    Condition,
    Experiment,
    Network,
    NetworkCell,
    Pipeline,
    Reporting,
    SameGroupShare,
    SparseNetwork,
    World,
    standardized,
    summarize_edges,
)
from socialsim.arrays import Array
from socialsim.rng import stream

DAYS, PERSISTENCE, KEPT, HABIT = 28, 0.64, 0.8, 0.8
PEOPLE, MANY_PEOPLE, GROUPS = 400, 2_000, 8
WITHIN, BETWEEN = 0.08, 0.02  # Chance that two of 400 people meet on a day.
MEMORY_BUDGET = 2**30  # Bytes for each process.
MINUTES = 10
KERNEL_COPIES = 2  # Applying a stage makes a second kernel while the first still exists.
MODELS = ("network", "sparse network", "independent events", "habits")
NETWORKS = MODELS[:2]
GAMMA_SHAPE, GAMMA_SCALE, ATTENDANCE = 0.5, 2, 0.7  # Of uneven networks: their activity, and the chance that a person is there on a day.
RELEASE_REPETITIONS, RELEASE_WORKERS = 10, 2  # Of the experiments in the comparison.
CONTACTS = 11  # Per person and day among equal people, with the chances above.
HUGE = 100_000  # People. Too many pairs for a Network.


@dataclass(frozen=True)
class Case:
    """One made-up network, or another model with the same expected contacts.

    ``density`` multiplies the chance that two people meet. ``by_day`` gives each day its own kernel, though all are alike.
    ``uneven`` gives each person their own activity, and leaves some out each day. ``dominated`` gives one person half of all
    activity. Uneven networks have other expected contacts than those of equal people.
    """

    people: int = PEOPLE
    groups: int = GROUPS
    density: float = 1.0
    model: str = "network"
    by_day: bool = False
    uneven: bool = False
    dominated: bool = False

    def network(self) -> Network:
        """Return people in groups of equal size. The same case always has the same people."""
        chance = self.density * np.where(np.eye(self.groups, dtype=bool), WITHIN, BETWEEN)
        names = tuple(f"group {number}" for number in range(self.groups))
        kind = SparseNetwork if self.model == "sparse network" else Network
        present, activity = np.ones((DAYS, self.people), bool), None
        if self.uneven:
            generator = stream(1, 0, "people")
            activity = generator.gamma(GAMMA_SHAPE, GAMMA_SCALE, self.people)
            present = generator.random(present.shape) < ATTENDANCE
        if self.dominated:
            activity = np.r_[self.people / 2, np.full(self.people - 1, self.people / 2 / (self.people - 1))]
        return kind(names, np.arange(self.people) % self.groups, present, chance, PERSISTENCE, activity=activity)

    def cell(self) -> Condition:
        """Return the condition to time. Each contact is recorded with the same chance in every model."""
        network = self.network()
        pipeline = Pipeline((Reporting(np.full((DAYS if self.by_day else 1, self.groups, self.groups), KEPT)),))
        if isinstance(network, SparseNetwork) or self.model == "network":
            return NetworkCell(network, np.ones(network.present.shape), pipeline)
        ones = np.ones(self.groups)
        world = World.create(network.groups, np.ones(DAYS), ones, ones, affinity=network.expected(), zones=np.zeros(DAYS, int))
        engine = AggregateEngine() if self.model == "independent events" else AgentEngine(self.people // self.groups, habit=HABIT)
        return Cell(world, pipeline, engine)


def kernel_bytes(groups: int, strata: int) -> int:
    """Return the memory of one ``Pipeline.kernel()``. ``strata`` is 1 unless loss differs by day."""
    return np.dtype(float).itemsize * strata * groups**2 * (groups + 1) ** 2


def fits(groups: int, strata: int) -> bool:
    """Say whether making the kernel stays within the memory of one process."""
    return KERNEL_COPIES * kernel_bytes(groups, strata) <= MEMORY_BUDGET


class Cost(NamedTuple):
    """Seconds, bytes and counts for one case. Times are medians over repetitions, except ``setup``."""

    setup: float
    total: float
    contacts: float
    recording: float
    estimate: float
    summary: float
    memory: int
    events: float
    pairs: int


def _clock(work: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    done = work()
    return done, time.perf_counter() - start


def peak_memory(of: int = resource.RUSAGE_SELF) -> int:
    """Return the most memory this process has used, or any finished one that it started, in bytes."""
    peak = resource.getrusage(of).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def measure(case: Case, repetitions: int) -> Cost:
    """Time one case in this process. Steps that a model does not have are NaN."""
    cell, setup = _clock(case.cell)
    analysis = Analysis(SameGroupShare(), standardized)
    setup += _clock(cell.recorded)[1]
    times, events = [], []
    for number in range(repetitions):
        records, drawing = _clock(lambda number=number: cell.draw(stream(1, number, "draw")))
        estimate = _clock(lambda records=records: analysis.estimate(records, cell.groups))[1]
        times.append([drawing + estimate, estimate])
        events.append(records.sum())
    memory = peak_memory()
    steps = [_time_steps(cell, number) for number in range(repetitions)] if isinstance(cell, NetworkCell) else [[np.nan] * 3]
    total, estimate = np.median(times, 0)
    contacts, recording, summary = np.median(steps, 0)
    pairs = case.people * (case.people - 1) // 2 if "network" in case.model else 0
    return Cost(setup, total, contacts, recording, estimate, summary, memory, float(np.mean(events)), pairs)


def _time_steps(cell: NetworkCell, number: int) -> list[float]:
    """Time the contacts alone, what recording adds to them, and the summary of people and pairs."""
    network = cell.network
    contacts = _clock(lambda: network.draw(stream(1, number, "draw")))[1]
    draw, both = _clock(lambda: cell.draw_edges(stream(1, number, "draw")))
    summary = _clock(lambda: summarize_edges(draw.recorded, network.group, network.present, draw.visible, draw.valid_day))[1]
    return [contacts, both - contacts, summary]


def alone[Result](work: Callable[[Case, int], Result], case: Case, repetitions: int) -> Result:
    """Measure a case in a new process."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(work, case, repetitions).result()


def time_draw(case: Case, repetitions: int) -> tuple[float, float, int]:
    """Return the median seconds to draw all contacts, the contacts per person and day, and the peak memory of this process.

    A single draw comes without one before it to warm up, because it is asked for when drawing is slow.
    """
    network = case.network()
    if repetitions > 1:
        network.draw(stream(1, repetitions, "draw"))
    drawn = [_clock(lambda number=number: network.draw(stream(1, number, "draw")).day.size) for number in range(repetitions)]
    contacts, seconds = np.array(drawn).T
    return float(np.median(seconds)), 2 * float(contacts.mean()) / case.people / DAYS, peak_memory()


def compare(case: Case, pairs: int) -> Array:
    """Return the seconds of whole experiments, [pairs, model], with each of ``NETWORKS`` in turn, after one of each to warm up."""
    cases = [replace(case, model=model) for model in NETWORKS]
    runs = [[60 * run_study(one, RELEASE_REPETITIONS, RELEASE_WORKERS) for one in cases] for _ in range(pairs + 1)]
    return np.array(runs[1:])


def run_study(case: Case, repetitions: int, workers: int) -> float:
    """Return the minutes that a whole experiment takes, from its start to its summary."""
    experiment = Experiment({"network": case.cell()}, {"share": Analysis(SameGroupShare(), standardized)}, repetitions, seed=1)
    return _clock(lambda: experiment.run(workers).summary())[1] / 60


def show(name: str, cost: Cost) -> str:
    """Format one case as text, in milliseconds and MiB."""
    steps = "".join(f"{1000 * value:10.2f}" for value in (cost.setup, cost.total, cost.contacts, cost.recording, cost.estimate, cost.summary))
    return f"{name:44s}{steps}{cost.memory / 2**20:10.0f}{cost.events:10.0f}{cost.pairs:12,d}"


def per_person(people: int, contacts: float, **changes: Any) -> Case:
    """Return a case in which equal people who are always there would have about so many contacts a day."""
    return Case(people, density=contacts / CONTACTS * PEOPLE / people, **changes)


def show_sparse(pairs: int, repetitions: int) -> None:
    """Print how ``SparseNetwork`` compares with ``Network``: whole experiments, and then the drawing alone."""
    print(f"\nWhole experiments: 2,000 people, {RELEASE_REPETITIONS} repetitions, {RELEASE_WORKERS} workers. Medians of {pairs} pairs of runs.")
    print(f"{'seconds':44s}" + "".join(f"{name:>16s}" for name in (*NETWORKS, "median ratio", "lowest", "highest")))
    for name, uneven in (("equal activity, everyone there", False), (f"Gamma activity, {ATTENDANCE:.0%} there", True)):
        seconds = compare(per_person(MANY_PEOPLE, CONTACTS, uneven=uneven), pairs)
        ratio = seconds[:, 0] / seconds[:, 1]
        print(f"{name:44s}" + "".join(f"{value:16.2f}" for value in (*np.median(seconds, 0), np.median(ratio), ratio.min(), ratio.max())))
    print(f"No worker used more than {peak_memory(resource.RUSAGE_CHILDREN) / 2**20:.0f} MiB.")

    print(f"\nDrawing all contacts on {DAYS} days. Medians of {repetitions} draws, or of one where marked.")
    print(f"{'':44s}{'contacts a day':>16s}{'seconds':>16s}{'MiB':>16s}")
    for people, contacts in ((PEOPLE, 11), (MANY_PEOPLE, 11), (MANY_PEOPLE, 55), (10_000, 10), (HUGE, 10)):
        for name, changes in (("equal", {}), ("Gamma", {"uneven": True}), ("one person has half", {"dominated": True})):
            for model in NETWORKS:
                slow = people > MANY_PEOPLE and (model == "network" or people == HUGE)
                if model == "network" and (people == HUGE or (slow and changes)):
                    continue
                case = replace(per_person(people, contacts, **changes), model=model)
                seconds, found, memory = alone(time_draw, case, 1 if slow else repetitions)
                label = f"{people:,}, {name}, {model}{' (one)' if slow else ''}"
                print(f"{label:44s}{found:16.1f}{seconds:16.3f}{memory / 2**20:16.0f}")


def main(argv: list[str] | None = None) -> None:
    """Print the cost of each case, and whether whole studies stay within the budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20, help="Repetitions for each case that is timed.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--studies", type=int, nargs=2, default=(1_000, 100), help="Repetitions of the two whole studies, or 0 to skip.")
    parser.add_argument("--sparse", type=int, metavar="PAIRS", help="Only compare the two kinds of network, with this many pairs of runs.")
    args = parser.parse_args(argv)
    print(
        f"{platform.machine()}, {os.cpu_count()} cores, Python {platform.python_version()}, NumPy {np.__version__}, socialsim {version('socialsim')}"
    )
    if args.sparse is not None:
        show_sparse(args.sparse, args.repetitions)
        return
    columns = ("setup", "total", "contacts", "recording", "estimate", "summary", "MiB", "records", "pairs")
    header = f"{'milliseconds per repetition':44s}" + "".join(f"{name:>{12 if name == 'pairs' else 10}s}" for name in columns)

    sizes = {
        "400 people": Case(),
        "2,000 people, same chance of meeting": Case(MANY_PEOPLE),
        "2,000 people, same contacts per person": Case(MANY_PEOPLE, density=PEOPLE / MANY_PEOPLE),
    }
    print("\nThe same expected contacts in each model.\n" + header)
    for name, case in sizes.items():
        print(f"{name}:")
        for model in MODELS:
            print(show(f"  {model}", alone(measure, replace(case, model=model), args.repetitions)))

    print("\nMore groups, 400 people.\n" + header)
    for groups in (4, 8, 16, 40, 80, 100):
        for strata, name in ((1, f"{groups} groups"), (DAYS, f"{groups} groups, loss differs by day")):
            size = f"kernel {kernel_bytes(groups, strata) / 2**20:,.0f} MiB"
            if fits(groups, strata):
                print(show(f"{name}, {size}", alone(measure, Case(groups=groups, by_day=strata > 1), args.repetitions)))
            else:
                print(f"{name}: skipped, {size}")

    print(f"\nWhole studies with {args.workers} workers. The budget is {MINUTES} minutes.")
    for case, repetitions in zip((Case(), Case(MANY_PEOPLE)), args.studies, strict=True):
        if repetitions:
            print(f"{case.people} people, {repetitions} repetitions: {run_study(case, repetitions, args.workers):.2f} minutes")


if __name__ == "__main__":
    main()
