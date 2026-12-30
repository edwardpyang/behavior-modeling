"""Ask why records show fewer referrals for one patient group, when several reasons look alike.

An event is a visit where a referral was worth deciding on. The "actor" side is the outcome, referred or
not, and the target side is the patient's group. Each stratum is one doctor. All data are made up.
"""

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from socialsim import ActorLabelError, Analysis, Cell, Experiment, OddsRatio, Pipeline, World
from socialsim.arrays import Array
from socialsim.observe import complete_cases
from socialsim.rng import stream

OUTCOMES = ("referred", "not referred")
PATIENTS = ("X", "Y", "Z")
PRACTICES, DOCTORS_PER_PRACTICE = 40, 8
VISITS = 20_000
WORLD_SEED = 2027
# The gap that every "looks the same" world is built to show in the records, comparing within practices.
RECORDED_GAP = 0.75

PRACTICE = np.repeat(np.arange(PRACTICES), DOCTORS_PER_PRACTICE)
SAME_DOCTOR = OddsRatio("referred", "Y", versus=("X",))
SAME_PRACTICE = OddsRatio("referred", "Y", versus=("X",), within=PRACTICE)


def clinic(sorting: float = 0.0) -> World:
    """Return a world where every doctor treats all patient groups alike.

    With ``sorting`` above zero, group Y patients see the doctors who refer less often.
    """
    rng = stream(WORLD_SEED, 0, "world")
    tendency = rng.normal(size=PRACTICE.size)
    refers = expit(-0.4 + 0.8 * tendency)
    patients = rng.dirichlet([12, 6, 2], PRACTICES)[PRACTICE]
    patients[:, PATIENTS.index("Y")] *= np.exp(-sorting * tendency)
    patients /= patients.sum(1, keepdims=True)
    visits = np.full(PRACTICE.size, VISITS / PRACTICE.size)
    return World.create(OUTCOMES, visits, np.stack([refers, 1 - refers], 1), patients, zones=PRACTICE, target_groups=PATIENTS)


def unequal_care(ratio: float) -> World:
    """Return a world where every doctor refers group Y less often, by this odds ratio."""
    return clinic().with_odds_ratio("referred", "Y", ratio, hold_target_totals=True)


def entry(group: str, rate: float) -> Pipeline:
    """Record this share of one group's referrals. The rest stay in the data as "not referred"."""
    confusion = np.stack([np.eye(2)] * len(PATIENTS))
    confusion[PATIENTS.index(group), 0] = [rate, 1 - rate]
    return Pipeline((ActorLabelError(confusion),))


def recorded_ratio(cell: Cell, question: OddsRatio) -> float:
    """Return the odds ratio that unlimited records would show."""
    return question.value(complete_cases(cell.pipeline.expected(cell.world.expected())), cell.world.groups)


def _solve(build: Callable[[float], Cell], goal: float, low: float, high: float) -> tuple[Cell, float]:
    """Find the setting at which the records show ``goal`` when patients of the same practice are compared."""
    setting = cast(float, brentq(lambda value: recorded_ratio(build(value), SAME_PRACTICE) - goal, low, high))
    return build(setting), setting


def scenarios() -> tuple[dict[str, Cell], dict[str, float]]:
    """Return each world, and the settings that make them look alike."""
    care, ratio = _solve(lambda value: Cell(unequal_care(value)), RECORDED_GAP, 0.3, 1)
    records, rate = _solve(lambda value: Cell(clinic(), entry("Y", value)), RECORDED_GAP, 0.3, 1)
    sorting, strength = _solve(lambda value: Cell(clinic(value)), RECORDED_GAP, 0, 3)
    hidden, hidden_rate = _solve(lambda value: Cell(unequal_care(ratio), entry("X", value)), 1, 0.3, 1)
    cells = {
        "no gap": Cell(clinic()),
        "doctors refer Y less": care,
        "Y's referrals go unrecorded": records,
        "Y sees doctors who refer less": sorting,
        "real gap, hidden by records": hidden,
    }
    settings = {
        "true_ratio": ratio,
        "entry_rate_y": rate,
        "sorting": strength,
        "entry_rate_x_when_hidden": hidden_rate,
    }
    return cells, settings


def audit(rate: float) -> tuple[float, int]:
    """Say what checking charts would find if missing entries explained the gap.

    Returns the share of group Y visits recorded as "not referred" that did have a referral, and how many of
    those charts give a 95% chance of finding at least one.
    """
    visits: Array = clinic().expected()[:, :, PATIENTS.index("Y")].sum(0)
    missed = visits[0] * (1 - rate)
    share = float(missed / (missed + visits[1]))
    return share, math.ceil(math.log(0.05) / math.log(1 - share))


def study(repetitions: int, seed: int) -> Experiment:
    """Return the experiment: both comparisons in every world."""
    analyses = {"same doctor": Analysis(SAME_DOCTOR), "same practice": Analysis(SAME_PRACTICE)}
    return Experiment(scenarios()[0], analyses, repetitions, seed)


def main(argv: list[str] | None = None) -> None:
    """Run the study, print its table and optionally save it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write the summary and manifest here as JSON.")
    args = parser.parse_args(argv)
    results = study(args.repetitions, args.seed).run(args.workers)
    settings = scenarios()[1]
    share, charts = audit(settings["entry_rate_y"])
    print(results.table())
    print("\nSettings that make the worlds look alike:")
    for name, value in settings.items():
        print(f"  {name}: {value:.3f}")
    print(f'\nIf missing entries explain it, {share:.1%} of Y\'s "not referred" charts hold a referral.')
    print(f"Checking {charts} of them would find at least one 95% of the time.")
    if args.output:
        saved = {"summary": [row._asdict() for row in results.summary()], "settings": settings, "manifest": results.manifest}
        args.output.write_text(json.dumps(saved, indent=2) + "\n")
        sys.stderr.write(f"wrote {args.output}\n")


if __name__ == "__main__":
    main()
