"""Measure how repeat people affect a test that treats events as independent.

Every cell has no true association, so each rejection is a false positive. All counts are made up.
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np

from socialsim import AgentEngine, Analysis, Cell, Experiment, OddsRatio, Pipeline, World, conditional_logit, mantel_haenszel
from socialsim.rng import stream

GROUPS = ("A", "B", "C", "D")
ZONES, STRATA_PER_ZONE = 12, 100
EVENTS = 25_000
WORLD_SEED = 2026

SIDES: tuple[Literal["actor", "target"], ...] = ("actor", "target")
PEOPLE = (100, 1_000)
CONCENTRATIONS = {"even": np.inf, "uneven": 0.1}
HABITS = (0.0, 0.25, 0.5, 0.9)
QUESTION = OddsRatio(actor="A", target="C")


def made_up_world() -> World:
    """Return a null world with uneven strata and a different mix of groups in each zone."""
    rng = stream(WORLD_SEED, 0, "world")
    zone = np.repeat(np.arange(ZONES), STRATA_PER_ZONE)
    size = rng.exponential(size=zone.size)
    actors = rng.dirichlet([6, 3, 1, 2], ZONES)
    targets = rng.dirichlet([4, 4, 2, 3], ZONES)
    return World.create(GROUPS, EVENTS * size / size.sum(), actors[zone], targets[zone], zones=zone)


def cells(world: World) -> dict[str, Cell]:
    """Return one cell per combination of repeated side, pool size, unevenness and habit."""
    return {
        f"repeat {side}s, {people} people, {name}, habit {habit}": Cell(world, engine=AgentEngine(people, concentration, habit, side))
        for side, people, (name, concentration), habit in product(SIDES, PEOPLE, CONCENTRATIONS.items(), HABITS)
    }


def repeat_share(world: World, cell: Cell) -> float:
    """Return the share of events whose person appears in more than one, from one draw."""
    events = cell.engine.draw(world, Pipeline(), stream(WORLD_SEED, 0, "repeat_share")).events
    if events is None:
        raise ValueError("this engine does not track people")
    counts = np.bincount(events["person"])
    return float(counts[counts > 1].sum() / counts.sum())


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: both estimators in every cell."""
    analyses = {"Mantel-Haenszel": Analysis(QUESTION, mantel_haenszel), "conditional logit": Analysis(QUESTION, conditional_logit)}
    return Experiment(cells(made_up_world()), analyses, repetitions, seed)


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its table and optionally save it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the summary and manifest here as JSON.")
    args = parser.parse_args(argv)
    experiment = study(args.repetitions, args.seed)
    results = experiment.run(args.workers)
    print(results.table())
    repeats = {name: repeat_share(cell.world, cell) for name, cell in cells(made_up_world()).items()}
    print("\nShare of events from people with more than one:")
    for name, share in repeats.items():
        print(f"  {name}: {share:.0%}")
    if args.output:
        rows = [row._asdict() for row in results.summary()]
        args.output.write_text(json.dumps({"summary": rows, "repeat_share": repeats, "manifest": results.manifest}, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()
